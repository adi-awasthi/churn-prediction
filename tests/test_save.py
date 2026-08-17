"""Unit tests for ModelPersistence."""

import json
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline
from src.models.save import ModelPersistence


def test_model_persistence(tmp_path: Path) -> None:
    """Test saving models and metadata."""
    from unittest.mock import patch

    with (
        patch("src.models.save._MODEL_PATH", tmp_path / "model.joblib"),
        patch("src.models.save._METADATA_PATH", tmp_path / "metadata.json"),
        patch("src.models.save._METRICS_CSV_PATH", tmp_path / "metrics.csv"),
        patch("src.models.save._SUMMARY_PATH", tmp_path / "summary.md"),
        patch("src.models.save._MODELS_DIR", tmp_path),
        patch("src.models.save._REPORTS_DIR", tmp_path),
    ):
        persistence = ModelPersistence()
        dummy_pipeline = Pipeline([("dummy", "passthrough")])

        # Test model saving
        persistence.save_model(dummy_pipeline, "DummyModel")
        assert (tmp_path / "model.joblib").exists()
        assert (tmp_path / "metadata.json").exists()

        with open(tmp_path / "metadata.json") as f:
            metadata = json.load(f)
            assert metadata["model_name"] == "DummyModel"
            assert metadata["project_version"] == "0.1.0"

        # Test metrics saving
        dummy_results = pd.DataFrame([{"Model": "DummyModel", "ROC AUC": 0.9}])
        persistence.save_metrics(dummy_results)
        assert (tmp_path / "metrics.csv").exists()

        # Test summary saving
        best_model_series = pd.Series(
            {
                "Model": "DummyModel",
                "ROC AUC": 0.9,
                "Accuracy": 0.9,
                "Precision": 0.9,
                "Recall": 0.9,
                "F1 Score": 0.9,
            }
        )
        persistence.save_best_model_summary(best_model_series)
        assert (tmp_path / "summary.md").exists()
