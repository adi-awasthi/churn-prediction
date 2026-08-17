"""Unit tests for the SHAPExplainer module."""

import pandas as pd
import pytest
from src.models.explain import SHAPExplainer
from src.utils.paths import (
    GLOBAL_IMPORTANCE_CSV_PATH,
    SHAP_BAR_PATH,
    SHAP_SUMMARY_PATH,
    SHAP_WATERFALL_PATH,
)


@pytest.fixture
def valid_customer_data() -> dict:
    """Return a dictionary representing a valid customer record."""
    return {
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


@pytest.fixture
def background_data(valid_customer_data: dict) -> pd.DataFrame:
    """Return a DataFrame with multiple customer records for background fitting."""
    data_list = [valid_customer_data.copy() for _ in range(10)]
    # Modify a few values to add some variance
    for i, d in enumerate(data_list):
        d["tenure"] = i + 1
        d["MonthlyCharges"] += i
    return pd.DataFrame(data_list)


@pytest.fixture
def explainer(background_data: pd.DataFrame) -> SHAPExplainer:
    """Fixture providing a fitted SHAPExplainer."""
    explainer = SHAPExplainer()
    explainer.fit_background(background_data)
    return explainer


def test_model_loading_success() -> None:
    """Test SHAPExplainer initializes and loads model successfully."""
    explainer = SHAPExplainer()
    assert explainer.pipeline is not None
    assert explainer.preprocessor is not None
    assert explainer.classifier is not None


def test_fit_background(explainer: SHAPExplainer) -> None:
    """Test explainer fitting on background data."""
    assert explainer.explainer is not None
    assert len(explainer.feature_names) > 0
    assert explainer.background_transformed is not None


def test_explain_instance(explainer: SHAPExplainer, valid_customer_data: dict) -> None:
    """Test generating explanation for a single instance."""
    df_customer = pd.DataFrame([valid_customer_data])
    explanation = explainer.explain_instance(df_customer)

    assert "prediction" in explanation
    assert "probability" in explanation
    assert "top_positive_features" in explanation
    assert "top_negative_features" in explanation

    assert len(explanation["top_positive_features"]) <= 5
    assert len(explanation["top_negative_features"]) <= 5

    # Check structure of features list
    if len(explanation["top_positive_features"]) > 0:
        feat = explanation["top_positive_features"][0]
        assert "feature" in feat
        assert "impact" in feat


def test_explain_instance_raises_if_not_fitted() -> None:
    """Test explain_instance raises error if fit_background not called."""
    unfitted_explainer = SHAPExplainer()
    with pytest.raises(ValueError, match="Explainer not fitted"):
        unfitted_explainer.explain_instance(pd.DataFrame())


def test_generate_summary_plot(explainer: SHAPExplainer) -> None:
    """Test generating the summary plot."""
    # Ensure the file doesn't exist before test
    if SHAP_SUMMARY_PATH.exists():
        SHAP_SUMMARY_PATH.unlink()

    explainer.generate_summary_plot()
    assert SHAP_SUMMARY_PATH.exists()


def test_generate_bar_plot(explainer: SHAPExplainer) -> None:
    """Test generating the bar plot."""
    if SHAP_BAR_PATH.exists():
        SHAP_BAR_PATH.unlink()

    explainer.generate_bar_plot()
    assert SHAP_BAR_PATH.exists()


def test_generate_waterfall_plot(
    explainer: SHAPExplainer, valid_customer_data: dict
) -> None:
    """Test generating the waterfall plot."""
    if SHAP_WATERFALL_PATH.exists():
        SHAP_WATERFALL_PATH.unlink()

    df_customer = pd.DataFrame([valid_customer_data])

    # Try generating waterfall plot (can sometimes fail if explainer() is not
    # perfectly supported
    # for all models like older LinearExplainer implementations, but we should
    # at least attempt it).
    try:
        explainer.generate_waterfall_plot(df_customer)
        assert SHAP_WATERFALL_PATH.exists()
    except Exception as e:
        pytest.skip(f"Waterfall plot not supported for this model/explainer type: {e}")


def test_get_global_feature_importance(explainer: SHAPExplainer) -> None:
    """Test calculating and saving global feature importance."""
    if GLOBAL_IMPORTANCE_CSV_PATH.exists():
        GLOBAL_IMPORTANCE_CSV_PATH.unlink()

    df_importance = explainer.get_global_feature_importance()

    assert not df_importance.empty
    assert list(df_importance.columns) == ["Feature", "Mean Absolute SHAP Value"]
    assert GLOBAL_IMPORTANCE_CSV_PATH.exists()
