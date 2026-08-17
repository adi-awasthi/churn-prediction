"""Unit tests for the DataPreprocessor and data loading."""

from src.data.loader import load_data
from src.data.preprocess import DataPreprocessor


def test_load_data() -> None:
    """Test that data loading returns a non-empty DataFrame."""
    df = load_data()
    assert not df.empty
    assert "Churn" in df.columns


def test_data_preprocessor() -> None:
    """Test that DataPreprocessor cleans the dataset properly."""
    df_raw = load_data()

    preprocessor = DataPreprocessor()
    df_clean = preprocessor.preprocess(df_raw)

    assert not df_clean.empty
    assert "customerID" not in df_clean.columns
    assert df_clean["TotalCharges"].dtype in [float, "float64"]
    assert not df_clean["TotalCharges"].isnull().any()
    assert df_clean["Churn"].isin([0, 1]).all()
