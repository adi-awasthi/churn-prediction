"""Unit tests for the PredictionService."""

import pandas as pd
import pytest
from src.models.predict import PredictionService
from src.utils.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


@pytest.fixture
def valid_customer_data() -> dict:
    """Return a dictionary representing a valid customer record."""
    data = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }
    return data


@pytest.fixture
def prediction_service() -> PredictionService:
    """Fixture to provide a PredictionService instance."""
    # Note: Assumes the model has already been trained and saved.
    # We could mock the load process, but an integration-style test
    # with the actual saved model is requested for verification.
    return PredictionService()


def test_model_loading_success(prediction_service: PredictionService) -> None:
    """Test that the model loads successfully and metadata is present."""
    assert prediction_service.model is not None
    assert prediction_service.metadata is not None
    assert "model_name" in prediction_service.metadata


def test_single_prediction_success(
    prediction_service: PredictionService, valid_customer_data: dict
) -> None:
    """Test successful churn prediction for a single customer."""
    df = pd.DataFrame([valid_customer_data])
    result = prediction_service.predict(df)

    assert "prediction" in result
    assert "label" in result
    assert "probability" in result
    assert result["prediction"] in [0, 1]
    assert result["label"] in ["No", "Yes"]
    assert 0.0 <= result["probability"] <= 1.0


def test_batch_prediction_success(
    prediction_service: PredictionService, valid_customer_data: dict
) -> None:
    """Test successful batch prediction for multiple customers."""
    # Create 3 identical rows
    df = pd.DataFrame([valid_customer_data] * 3)
    results_df = prediction_service.predict_batch(df)

    assert len(results_df) == 3
    assert list(results_df.columns) == ["prediction", "label", "probability"]


def test_validation_missing_columns(
    prediction_service: PredictionService, valid_customer_data: dict
) -> None:
    """Test validation raises ValueError when columns are missing."""
    data = valid_customer_data.copy()
    del data["gender"]
    df = pd.DataFrame([data])

    with pytest.raises(ValueError, match="Missing required features"):
        prediction_service.validate_input(df)


def test_validation_unexpected_columns(
    prediction_service: PredictionService, valid_customer_data: dict
) -> None:
    """Test validation raises ValueError when unexpected columns exist."""
    data = valid_customer_data.copy()
    data["ExtraColumn"] = "Value"
    df = pd.DataFrame([data])

    with pytest.raises(ValueError, match="Unexpected features provided"):
        prediction_service.validate_input(df)


def test_validation_empty_dataframe(prediction_service: PredictionService) -> None:
    """Test validation raises ValueError for empty DataFrame."""
    df = pd.DataFrame(columns=CATEGORICAL_FEATURES + NUMERICAL_FEATURES)

    with pytest.raises(ValueError, match="Input DataFrame is empty"):
        prediction_service.validate_input(df)


def test_validation_null_values(
    prediction_service: PredictionService, valid_customer_data: dict
) -> None:
    """Test validation raises ValueError when data contains nulls."""
    data = valid_customer_data.copy()
    data["tenure"] = None
    df = pd.DataFrame([data])

    with pytest.raises(ValueError, match="Input data contains null values"):
        prediction_service.validate_input(df)


def test_predict_incorrect_row_count(
    prediction_service: PredictionService, valid_customer_data: dict
) -> None:
    """Test predict() raises error if not exactly 1 row."""
    df = pd.DataFrame([valid_customer_data] * 2)

    with pytest.raises(ValueError, match="Expected exactly 1 record"):
        prediction_service.predict(df)
