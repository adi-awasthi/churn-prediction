"""Model persistence utilities for ChurnSense AI.

Provides saving and loading of trained sklearn Pipelines (including
the preprocessing step and classifier), evaluation metrics, and
human-readable markdown reports.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from src.utils.paths import (
    METADATA_PATH as _METADATA_PATH,
)
from src.utils.paths import (
    METRICS_CSV_PATH as _METRICS_CSV_PATH,
)
from src.utils.paths import (
    MODEL_PATH as _MODEL_PATH,
)
from src.utils.paths import (
    MODELS_DIR as _MODELS_DIR,
)
from src.utils.paths import (
    REPORTS_DIR as _REPORTS_DIR,
)
from src.utils.paths import (
    SUMMARY_PATH as _SUMMARY_PATH,
)

logger = logging.getLogger(__name__)

_PROJECT_VERSION = "0.1.0"


class ModelPersistence:
    """Handles saving and loading of trained models and evaluation artifacts.

    All output paths are resolved relative to the project root so
    that the class works regardless of the caller's working directory.
    """

    # ----------------------------------------------------------
    # Save Model
    # ----------------------------------------------------------

    def save_model(
        self,
        pipeline: Pipeline,
        model_name: str,
        metric_used: str = "ROC AUC",
    ) -> Path:
        """Serialize a trained sklearn Pipeline to disk with metadata.

        Creates the ``models/`` directory if it does not exist. Saves
        the pipeline as ``best_model.joblib`` and writes a companion
        ``model_metadata.json`` with provenance information.

        Args:
        ----
            pipeline: A fitted sklearn Pipeline containing both
                the preprocessor and the classifier.
            model_name: Human-readable name of the model
                (e.g. ``"Logistic Regression"``).
            metric_used: The evaluation metric used to select this
                model. Defaults to ``"ROC AUC"``.

        Returns:
        -------
            Path to the saved ``.joblib`` file.

        Raises:
        ------
            OSError: If the directory cannot be created or the file
                cannot be written (e.g. permission error).

        """
        try:
            _MODELS_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # pragma: no cover
            logger.error("Failed to create models directory: %s", exc)
            raise

        # Save pipeline
        try:
            joblib.dump(pipeline, _MODEL_PATH)
            logger.info("Model saved: %s", _MODEL_PATH)
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to save model: %s", exc)
            raise

        # Save metadata
        metadata = {
            "model_name": model_name,
            "training_timestamp": datetime.now(timezone.utc).isoformat(),
            "sklearn_version": sklearn.__version__,
            "project_version": _PROJECT_VERSION,
            "evaluation_metric_used": metric_used,
        }

        try:
            _METADATA_PATH.write_text(
                json.dumps(metadata, indent=2) + "\n",
                encoding="utf-8",
            )
            logger.info("Metadata saved: %s", _METADATA_PATH)
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to save metadata: %s", exc)
            raise

        return _MODEL_PATH

    # ----------------------------------------------------------
    # Load Model
    # ----------------------------------------------------------

    def load_model(self) -> Pipeline:
        """Load a previously saved sklearn Pipeline from disk.

        Returns
        -------
            The fitted Pipeline (preprocessor + classifier).

        Raises
        ------
            FileNotFoundError: If ``best_model.joblib`` does not exist.
            RuntimeError: If the file exists but cannot be deserialized
                (e.g. corrupted or incompatible sklearn version).

        """
        if not _MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No saved model found at: {_MODEL_PATH}\n"
                f"Run the training pipeline first to generate a model."
            )

        try:
            pipeline: Pipeline = joblib.load(_MODEL_PATH)
            logger.info("Model loaded: %s", _MODEL_PATH)
            return pipeline
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Failed to load model from {_MODEL_PATH}. "
                f"The file may be corrupted or incompatible with "
                f"sklearn {sklearn.__version__}."
            ) from exc

    # ----------------------------------------------------------
    # Save Metrics CSV
    # ----------------------------------------------------------

    def save_metrics(self, results: pd.DataFrame) -> Path:
        """Save the evaluation results DataFrame as a CSV file.

        Creates the ``reports/`` directory if it does not exist.

        Args:
        ----
            results: DataFrame produced by
                ``ModelEvaluator.evaluate_all_models()``.

        Returns:
        -------
            Path to the saved CSV file.

        Raises:
        ------
            OSError: If the directory cannot be created or the file
                cannot be written.

        """
        try:
            _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # pragma: no cover
            logger.error("Failed to create reports directory: %s", exc)
            raise

        try:
            results.to_csv(_METRICS_CSV_PATH, index=False)
            logger.info("Metrics saved: %s", _METRICS_CSV_PATH)
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to save metrics CSV: %s", exc)
            raise

        return _METRICS_CSV_PATH

    # ----------------------------------------------------------
    # Save Best Model Summary (Markdown)
    # ----------------------------------------------------------

    def save_best_model_summary(
        self,
        best: pd.Series,
    ) -> Path:
        """Generate a markdown report for the best-performing model.

        Creates the ``reports/`` directory if it does not exist.

        Args:
        ----
            best: Series representing the best model row, as returned
                by ``ModelEvaluator.get_best_model()``.

        Returns:
        -------
            Path to the generated markdown file.

        Raises:
        ------
            OSError: If the directory cannot be created or the file
                cannot be written.

        """
        try:
            _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # pragma: no cover
            logger.error("Failed to create reports directory: %s", exc)
            raise

        report = (
            f"# Best Model Summary\n"
            f"\n"
            f"**Model**: {best['Model']}\n"
            f"\n"
            f"## Evaluation Metrics\n"
            f"\n"
            f"| Metric    | Score  |\n"
            f"|-----------|--------|\n"
            f"| Accuracy  | {best['Accuracy']:.4f} |\n"
            f"| Precision | {best['Precision']:.4f} |\n"
            f"| Recall    | {best['Recall']:.4f} |\n"
            f"| F1 Score  | {best['F1 Score']:.4f} |\n"
            f"| ROC AUC   | {best['ROC AUC']:.4f} |\n"
            f"\n"
            f"---\n"
            f"\n"
            "*Generated: *"
            f"*{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}*\n"
        )

        try:
            _SUMMARY_PATH.write_text(report, encoding="utf-8")
            logger.info("Best model summary saved: %s", _SUMMARY_PATH)
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to save summary report: %s", exc)
            raise

        return _SUMMARY_PATH
