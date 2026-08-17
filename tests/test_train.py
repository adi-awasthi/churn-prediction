"""Unit tests for ModelTrainer and pipeline."""

import pandas as pd
from sklearn.pipeline import Pipeline
from src.data.pipeline import get_preprocessing_pipeline
from src.models.train import ModelTrainer
from src.utils.config import TARGET_COLUMN


def test_preprocessing_pipeline() -> None:
    """Test that the preprocessing pipeline is valid."""
    pipeline = get_preprocessing_pipeline()
    assert hasattr(pipeline, "fit")
    assert hasattr(pipeline, "transform")


def test_model_trainer() -> None:
    """Test that models can be trained successfully."""
    # Create dummy data
    X_train = pd.DataFrame(
        {
            "tenure": [1, 2, 3, 4],
            "MonthlyCharges": [29.85, 56.95, 53.85, 42.30],
            "TotalCharges": [29.85, 108.15, 108.15, 1840.75],
            "gender": ["Female", "Male", "Male", "Male"],
            "SeniorCitizen": [0, 0, 0, 0],
            "Partner": ["Yes", "No", "No", "No"],
            "Dependents": ["No", "No", "No", "No"],
            "PhoneService": ["No", "Yes", "Yes", "No"],
            "MultipleLines": ["No phone service", "No", "No", "No phone service"],
            "InternetService": ["DSL", "DSL", "DSL", "DSL"],
            "OnlineSecurity": ["No", "Yes", "Yes", "Yes"],
            "OnlineBackup": ["Yes", "No", "Yes", "No"],
            "DeviceProtection": ["No", "No", "No", "Yes"],
            "TechSupport": ["No", "No", "No", "Yes"],
            "StreamingTV": ["No", "No", "No", "No"],
            "StreamingMovies": ["No", "No", "No", "No"],
            "Contract": ["Month-to-month", "One year", "Month-to-month", "One year"],
            "PaperlessBilling": ["Yes", "No", "Yes", "No"],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Mailed check",
                "Bank transfer (automatic)",
            ],
        }
    )
    y_train = pd.Series([0, 0, 1, 0], name=TARGET_COLUMN)

    pipeline = get_preprocessing_pipeline()
    trainer = ModelTrainer(pipeline)

    # Train just Logistic Regression to keep test fast
    # By mocking out other models or just testing the whole trainer
    # The default trainer trains LogisticRegression, DecisionTree, RandomForest, XGBoost
    models = trainer.train_all_models(X_train, y_train)

    assert len(models) == 4
    for _, model in models.items():
        assert isinstance(model, Pipeline)
        assert hasattr(model, "predict")
