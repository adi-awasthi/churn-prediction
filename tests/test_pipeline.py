"""Unit tests for the main training pipeline."""

from unittest.mock import patch

from src.train_pipeline import main


def test_train_pipeline() -> None:
    """Test that the training pipeline executes without crashing."""
    # We will mock the save functions to avoid overwriting production artifacts
    # during testing
    with (
        patch("src.models.save.ModelPersistence.save_model"),
        patch("src.models.save.ModelPersistence.save_metrics"),
        patch("src.models.save.ModelPersistence.save_best_model_summary"),
        patch("src.models.evaluate.ModelEvaluator.save_evaluation_plots"),
        patch("src.models.explain.SHAPExplainer.generate_summary_plot"),
        patch("src.models.explain.SHAPExplainer.generate_bar_plot"),
        patch("src.models.explain.SHAPExplainer.get_global_feature_importance"),
    ):
        # Execute the main pipeline
        main()
