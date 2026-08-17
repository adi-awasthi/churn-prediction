"""Model evaluation utilities for ChurnSense AI."""

import logging

import matplotlib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

from src.utils.paths import REPORTS_DIR  # noqa: E402

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluates trained sklearn Pipelines on a hold-out test set.

    Computes classification metrics (Accuracy, Precision, Recall,
    F1, ROC AUC) and provides comparison across multiple models.
    """

    def evaluate_model(
        self,
        model: Pipeline,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict[str, float]:
        """Compute classification metrics for a single trained model.

        Args:
        ----
            model: A fitted sklearn Pipeline.
            X_test: Test feature matrix.
            y_test: Test target vector.

        Returns:
        -------
            Dictionary of metric names to scores.

        """
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        return {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions),
            "Recall": recall_score(y_test, predictions),
            "F1 Score": f1_score(y_test, predictions),
            "ROC AUC": roc_auc_score(y_test, probabilities),
        }

    def evaluate_all_models(
        self,
        models: dict[str, Pipeline],
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> pd.DataFrame:
        """Evaluate all trained models and return a comparison table.

        Args:
        ----
            models: Dictionary mapping model names to fitted Pipelines.
            X_test: Test feature matrix.
            y_test: Test target vector.

        Returns:
        -------
            DataFrame with one row per model and columns for each metric.

        """
        rows: list[dict[str, object]] = []

        for name, model in models.items():
            logger.info("Evaluating: %s", name)
            metrics = self.evaluate_model(model, X_test, y_test)
            metrics["Model"] = name
            rows.append(metrics)

        results = pd.DataFrame(rows)

        return results[
            ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
        ]

    def get_best_model(
        self,
        results: pd.DataFrame,
        metric: str = "ROC AUC",
    ) -> pd.Series:
        """Return the row of the best-performing model by a given metric.

        Args:
        ----
            results: DataFrame produced by ``evaluate_all_models``.
            metric: Column name to sort by. Defaults to ``"ROC AUC"``.

        Returns:
        -------
            Series representing the top-ranked model row.

        """
        return results.sort_values(by=metric, ascending=False).iloc[0]

    def save_evaluation_plots(
        self,
        model: Pipeline,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> None:
        """Generate and save evaluation plots for the best model.

        Saves Confusion Matrix, ROC Curve, and Precision-Recall Curve.
        """
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        logger.info("Generating Confusion Matrix plot...")
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_estimator(
            model, X_test, y_test, ax=ax, cmap="Blues"
        )
        plt.title("Confusion Matrix")
        plt.savefig(REPORTS_DIR / "confusion_matrix.png", bbox_inches="tight", dpi=300)
        plt.close(fig)

        logger.info("Generating ROC Curve plot...")
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
        plt.plot([0, 1], [0, 1], "k--", label="Chance")
        plt.title("Receiver Operating Characteristic (ROC) Curve")
        plt.legend()
        plt.savefig(REPORTS_DIR / "roc_curve.png", bbox_inches="tight", dpi=300)
        plt.close(fig)

        logger.info("Generating Precision-Recall Curve plot...")
        fig, ax = plt.subplots(figsize=(6, 5))
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax)
        plt.title("Precision-Recall Curve")
        plt.savefig(
            REPORTS_DIR / "precision_recall_curve.png", bbox_inches="tight", dpi=300
        )
        plt.close(fig)
