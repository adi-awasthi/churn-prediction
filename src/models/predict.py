"""Prediction service for ChurnSense AI.

Provides a robust inference layer that acts as the backend for
all future interfaces (Streamlit, FastAPI, etc.). Independent of
any specific web framework.
"""

import json
import logging
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.utils.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from src.utils.paths import METADATA_PATH, MODEL_PATH

logger = logging.getLogger(__name__)


class PredictionService:
    """Production-grade inference service for ChurnSense AI.

    Loads the saved model pipeline and metadata. Provides validation
    and prediction methods for single and batch customer data.
    """

    def __init__(self) -> None:
        """Initialize the prediction service.

        Loads the best model pipeline and its metadata from disk.

        Raises
        ------
            FileNotFoundError: If the model file is missing.
            RuntimeError: If the model file is corrupted.

        """
        logger.info("Initializing PredictionService...")
        self.model = self._load_model()
        self.metadata = self.get_model_info()

        # The features expected by the pipeline during prediction
        self.expected_features = set(CATEGORICAL_FEATURES + NUMERICAL_FEATURES)
        logger.info("PredictionService initialized successfully.")

    def _load_model(self) -> Pipeline:
        """Load the trained model pipeline from disk."""
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                f"Ensure the training pipeline has been executed."
            )

        try:
            model = joblib.load(MODEL_PATH)
            logger.info("Model pipeline loaded successfully.")
            return model
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Failed to load model from {MODEL_PATH}. "
                f"The file may be corrupted."
            ) from exc

    def get_model_info(self) -> dict[str, Any]:
        """Read and return the model metadata.

        Returns
        -------
            Dictionary containing model metadata (name, metrics, etc.).

        """
        if not METADATA_PATH.exists():
            logger.warning("Metadata file not found at %s.", METADATA_PATH)
            return {}

        try:
            with open(METADATA_PATH, encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to read metadata: %s", exc)
            return {}

    def validate_input(self, df: pd.DataFrame) -> None:
        """Validate raw customer data before prediction.

        Args:
        ----
            df: DataFrame containing customer features.

        Raises:
        ------
            ValueError: If the DataFrame is empty, contains missing/unexpected
                columns, has duplicate columns, or contains null values.

        """
        logger.info("Validating input data...")

        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        if df.columns.duplicated().any():
            raise ValueError("Input DataFrame contains duplicate columns.")

        input_features = set(df.columns)
        missing_features = self.expected_features - input_features
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")

        unexpected_features = input_features - self.expected_features
        if unexpected_features:
            raise ValueError(f"Unexpected features provided: {unexpected_features}")

        if df.isnull().any().any():
            raise ValueError("Input data contains null values.")

        logger.info("Input data validation passed.")

    def predict(self, df: pd.DataFrame) -> dict[str, Any]:
        """Predict churn for a single customer.

        Args:
        ----
            df: DataFrame containing exactly one customer record.

        Returns:
        -------
            Dictionary with 'prediction' (0 or 1), 'label' ("No" or "Yes"),
            and 'probability' (float).

        Raises:
        ------
            ValueError: If validation fails or if the DataFrame contains
                more or less than one record.

        """
        if len(df) != 1:
            raise ValueError(
                f"Expected exactly 1 record for single prediction, got {len(df)}."
            )

        self.validate_input(df)

        try:
            logger.info("Running single prediction...")
            probability = float(self.model.predict_proba(df)[0, 1])
            prediction = int(self.model.predict(df)[0])
            label = "Yes" if prediction == 1 else "No"

            result = {
                "prediction": prediction,
                "label": label,
                "probability": probability,
            }
            logger.info("Single prediction successful: %s", result)
            return result
        except Exception as exc:  # pragma: no cover
            logger.error("Prediction failed: %s", exc)
            raise

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict churn for multiple customers.

        Args:
        ----
            df: DataFrame containing multiple customer records.

        Returns:
        -------
            DataFrame with 'prediction', 'label', and 'probability'
            for every customer.

        Raises:
        ------
            ValueError: If validation fails.

        """
        self.validate_input(df)

        try:
            logger.info("Running batch prediction for %d records...", len(df))
            probabilities = self.model.predict_proba(df)[:, 1]
            predictions = self.model.predict(df)

            results_df = pd.DataFrame(
                {
                    "prediction": predictions,
                    "label": ["Yes" if p == 1 else "No" for p in predictions],
                    "probability": probabilities,
                }
            )
            logger.info("Batch prediction successful.")
            return results_df
        except Exception as exc:  # pragma: no cover
            logger.error("Batch prediction failed: %s", exc)
            raise
