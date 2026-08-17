"""Explainable AI module for ChurnSense AI using SHAP.

Provides deep insights into model predictions by calculating feature
contributions for both individual customers and global datasets.
Designed as an independent backend service.
"""

import logging
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.utils.paths import (
    GLOBAL_IMPORTANCE_CSV_PATH,
    MODEL_PATH,
    SHAP_BAR_PATH,
    SHAP_SUMMARY_PATH,
    SHAP_WATERFALL_PATH,
)

# Use non-interactive backend for generating plots in a headless service
matplotlib.use("Agg")

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """Production-grade explainability service for ChurnSense AI.

    Loads the saved model pipeline, automatically determines the correct
    SHAP explainer for the classifier, recovers transformed feature names,
    and generates both data and visual artifacts.
    """

    def __init__(self) -> None:
        """Initialize the SHAPExplainer.

        Loads the best model pipeline and extracts the preprocessor and
        classifier components.

        Raises
        ------
            FileNotFoundError: If the model file is missing.
            RuntimeError: If the model file is corrupted.

        """
        logger.info("Initializing SHAPExplainer...")

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                f"Ensure the training pipeline has been executed."
            )

        try:
            self.pipeline: Pipeline = joblib.load(MODEL_PATH)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Failed to load model from {MODEL_PATH}. "
                f"The file may be corrupted."
            ) from exc

        try:
            self.preprocessor = self.pipeline.named_steps["preprocessor"]
            self.classifier = self.pipeline.named_steps["classifier"]
        except KeyError as exc:
            raise RuntimeError(
                "The saved pipeline is missing 'preprocessor' or 'classifier' steps."
            ) from exc

        self.explainer: Any = None
        self.feature_names: list[str] = []
        self.background_transformed: np.ndarray | None = None

        logger.info("SHAPExplainer initialized successfully.")

    def fit_background(self, df_train: pd.DataFrame) -> None:
        """Fit the appropriate SHAP explainer using the training data.

        Transforms the background dataset using the saved preprocessor,
        recovers feature names (handling OneHotEncoding), and selects
        either a TreeExplainer or LinearExplainer based on the model.

        Args:
        ----
            df_train: Raw training dataset (before preprocessing).

        """
        logger.info("Fitting SHAP explainer with background data...")

        try:
            # Transform data and get feature names
            transformed_data = self.preprocessor.transform(df_train)

            # Handle sparse matrices returned by preprocessor
            if hasattr(transformed_data, "toarray"):
                self.background_transformed = transformed_data.toarray()
            else:
                self.background_transformed = transformed_data

            self.feature_names = self.preprocessor.get_feature_names_out().tolist()

            # Determine explainer type
            model_class_name = type(self.classifier).__name__

            if model_class_name in [
                "RandomForestClassifier",
                "DecisionTreeClassifier",
                "XGBClassifier",
                "GradientBoostingClassifier",
                "LGBMClassifier",
            ]:
                logger.info("Detected tree-based model: %s", model_class_name)
                self.explainer = shap.TreeExplainer(self.classifier)
            elif model_class_name in ["LogisticRegression", "LinearSVC"]:
                logger.info("Detected linear model: %s", model_class_name)
                # LinearExplainer requires the background data
                self.explainer = shap.LinearExplainer(
                    self.classifier, self.background_transformed
                )
            else:
                logger.info("Fallback to KernelExplainer for: %s", model_class_name)
                background_sample = shap.kmeans(self.background_transformed, 50)
                self.explainer = shap.KernelExplainer(
                    self.classifier.predict_proba, background_sample
                )

            logger.info("SHAP explainer fitted successfully.")
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to fit SHAP explainer: %s", exc)
            raise

    def _get_positive_class_shap_values(self, shap_values: Any) -> np.ndarray:
        """Extract SHAP values for the positive class (Churn=Yes).

        SHAP output formats vary between explainers and models (some
        return lists of arrays, others return a single array or Explanation object).
        """
        # If it's an Explanation object (newer SHAP API)
        if hasattr(shap_values, "values"):
            values = shap_values.values
            if len(values.shape) == 3:  # (samples, features, classes)
                return values[:, :, 1]
            return values  # already (samples, features)

        # If it's a list (older API for TreeExplainer on binary classification)
        if isinstance(shap_values, list):
            return shap_values[1]

        # If it's a 3D array (samples, features, classes)
        if len(np.array(shap_values).shape) == 3:
            return np.array(shap_values)[:, :, 1]

        # Default assuming it's already (samples, features)
        return np.array(shap_values)

    def explain_instance(self, df_customer: pd.DataFrame) -> dict[str, Any]:
        """Generate SHAP explanations for a single customer.

        Args:
        ----
            df_customer: DataFrame containing exactly one raw customer record.

        Returns:
        -------
            Dictionary with prediction, probability, and top positive/negative
            feature contributions.

        Raises:
        ------
            ValueError: If the explainer is not fitted or input is not 1 row.

        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit_background() first.")

        if len(df_customer) != 1:
            raise ValueError(f"Expected exactly 1 record, got {len(df_customer)}.")

        try:
            # Predict
            probability = float(self.pipeline.predict_proba(df_customer)[0, 1])
            prediction = int(self.pipeline.predict(df_customer)[0])

            # Transform and explain
            transformed_customer = self.preprocessor.transform(df_customer)
            if hasattr(transformed_customer, "toarray"):
                transformed_customer = transformed_customer.toarray()

            raw_shap_values = self.explainer.shap_values(transformed_customer)
            instance_shap_values = self._get_positive_class_shap_values(
                raw_shap_values
            )[0]

            # Combine feature names with their SHAP values
            contributions = [
                {"feature": fname, "impact": float(val)}
                for fname, val in zip(
                    self.feature_names, instance_shap_values, strict=False
                )
            ]

            # Sort by impact
            contributions_sorted = sorted(contributions, key=lambda x: x["impact"])

            # Top 5 negative (reducing churn probability)
            top_negative = [c for c in contributions_sorted if c["impact"] < 0][:5]

            # Top 5 positive (increasing churn probability)
            top_positive = [c for c in contributions_sorted if c["impact"] > 0][-5:]
            top_positive.reverse()  # Highest impact first

            return {
                "prediction": prediction,
                "probability": probability,
                "top_positive_features": top_positive,
                "top_negative_features": top_negative,
            }
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to explain instance: %s", exc)
            raise

    def generate_summary_plot(self) -> None:
        """Generate and save a global SHAP summary plot.

        Saves to `reports/shap_summary.png`.
        """
        if self.explainer is None or self.background_transformed is None:
            raise ValueError("Explainer not fitted. Call fit_background() first.")

        logger.info("Generating SHAP summary plot...")
        try:
            raw_shap_values = self.explainer.shap_values(self.background_transformed)
            shap_values = self._get_positive_class_shap_values(raw_shap_values)

            plt.figure(figsize=(10, 8))
            shap.summary_plot(
                shap_values,
                features=self.background_transformed,
                feature_names=self.feature_names,
                show=False,
            )
            SHAP_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(SHAP_SUMMARY_PATH, bbox_inches="tight", dpi=300)
            plt.close()
            logger.info("Summary plot saved to %s", SHAP_SUMMARY_PATH)
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to generate summary plot: %s", exc)
            raise

    def generate_bar_plot(self) -> None:
        """Generate and save a global SHAP feature importance bar plot.

        Saves to `reports/shap_feature_importance.png`.
        """
        if self.explainer is None or self.background_transformed is None:
            raise ValueError("Explainer not fitted. Call fit_background() first.")

        logger.info("Generating SHAP bar plot...")
        try:
            raw_shap_values = self.explainer.shap_values(self.background_transformed)
            shap_values = self._get_positive_class_shap_values(raw_shap_values)

            plt.figure(figsize=(10, 8))
            shap.summary_plot(
                shap_values,
                features=self.background_transformed,
                feature_names=self.feature_names,
                plot_type="bar",
                show=False,
            )
            SHAP_BAR_PATH.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(SHAP_BAR_PATH, bbox_inches="tight", dpi=300)
            plt.close()
            logger.info("Bar plot saved to %s", SHAP_BAR_PATH)
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to generate bar plot: %s", exc)
            raise

    def generate_waterfall_plot(self, df_customer: pd.DataFrame) -> None:
        """Generate and save a SHAP waterfall plot for a single instance.

        Saves to `reports/shap_waterfall.png`.

        Args:
        ----
            df_customer: DataFrame containing exactly one raw customer record.

        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit_background() first.")

        if len(df_customer) != 1:
            raise ValueError(f"Expected exactly 1 record, got {len(df_customer)}.")

        logger.info("Generating SHAP waterfall plot...")
        try:
            transformed_customer = self.preprocessor.transform(df_customer)
            if hasattr(transformed_customer, "toarray"):
                transformed_customer = transformed_customer.toarray()

            # Note: waterfall plot requires a shap.Explanation object
            # For TreeExplainer/LinearExplainer, calling explainer(data) produces this.
            explanation = self.explainer(transformed_customer)

            # Extract the positive class explanation if multi-class output
            if len(explanation.values.shape) == 3:
                explanation = explanation[:, :, 1]

            # Extract the single instance explanation
            instance_explanation = explanation[0]
            instance_explanation.feature_names = self.feature_names

            plt.figure(figsize=(10, 8))
            shap.plots.waterfall(instance_explanation, show=False)
            SHAP_WATERFALL_PATH.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(SHAP_WATERFALL_PATH, bbox_inches="tight", dpi=300)
            plt.close()
            logger.info("Waterfall plot saved to %s", SHAP_WATERFALL_PATH)
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to generate waterfall plot: %s", exc)
            raise

    def get_global_feature_importance(self) -> pd.DataFrame:
        """Calculate mean absolute SHAP values and save to CSV.

        Returns
        -------
            DataFrame with 'Feature' and 'Mean Absolute SHAP Value',
            sorted descending.

        """
        if self.explainer is None or self.background_transformed is None:
            raise ValueError("Explainer not fitted. Call fit_background() first.")

        logger.info("Calculating global feature importance...")
        try:
            raw_shap_values = self.explainer.shap_values(self.background_transformed)
            shap_values = self._get_positive_class_shap_values(raw_shap_values)

            # Calculate mean absolute importance for each feature
            mean_abs_shap = np.abs(shap_values).mean(axis=0)

            df_importance = pd.DataFrame(
                {
                    "Feature": self.feature_names,
                    "Mean Absolute SHAP Value": mean_abs_shap,
                }
            ).sort_values(by="Mean Absolute SHAP Value", ascending=False)

            GLOBAL_IMPORTANCE_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
            df_importance.to_csv(GLOBAL_IMPORTANCE_CSV_PATH, index=False)
            logger.info(
                "Global feature importance saved to %s", GLOBAL_IMPORTANCE_CSV_PATH
            )

            return df_importance
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to calculate global feature importance: %s", exc)
            raise
