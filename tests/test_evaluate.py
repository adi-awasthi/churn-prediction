"""Unit tests for ModelEvaluator."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.models.evaluate import ModelEvaluator
from src.utils.paths import REPORTS_DIR


def test_model_evaluator() -> None:
    """Test evaluating models and generating plots."""
    # Create dummy data
    X_test = pd.DataFrame(
        {
            "feat1": [1, 2, 3, 4, 5, 6, 7, 8],
            "feat2": [8, 7, 6, 5, 4, 3, 2, 1],
        }
    )
    y_test = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    # Create dummy trained model
    model = Pipeline([("classifier", LogisticRegression())])
    model.fit(X_test, y_test)

    evaluator = ModelEvaluator()

    # Test single evaluation
    metrics = evaluator.evaluate_model(model, X_test, y_test)
    assert "ROC AUC" in metrics
    assert "Accuracy" in metrics

    # Test all evaluation
    models = {"TestModel": model}
    results = evaluator.evaluate_all_models(models, X_test, y_test)
    assert not results.empty
    assert results.iloc[0]["Model"] == "TestModel"

    # Test best model extraction
    best = evaluator.get_best_model(results)
    assert best["Model"] == "TestModel"

    # Test plotting
    evaluator.save_evaluation_plots(model, X_test, y_test)

    assert (REPORTS_DIR / "confusion_matrix.png").exists()
    assert (REPORTS_DIR / "roc_curve.png").exists()
    assert (REPORTS_DIR / "precision_recall_curve.png").exists()
