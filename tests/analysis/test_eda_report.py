"""Tests for the EDA Reporting Module."""

import pathlib

import pandas as pd
import pytest
from src.analysis.eda_report import EDAReportGenerator
from src.utils.config import TARGET_COLUMN


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a sample dataframe for testing."""
    return pd.DataFrame(
        {
            TARGET_COLUMN: [0, 1, 0, 1, 0],
            "Contract": [
                "Month-to-month",
                "One year",
                "Two year",
                "Month-to-month",
                "One year",
            ],
            "InternetService": ["DSL", "Fiber optic", "No", "DSL", "Fiber optic"],
            "TechSupport": ["Yes", "No", "No internet service", "Yes", "No"],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
            ],
            "MonthlyCharges": [29.85, 56.95, 53.85, 42.30, 70.70],
            "tenure": [1, 34, 2, 45, 8],
        }
    )


def test_eda_report_generator(tmp_path: pathlib.Path, sample_df: pd.DataFrame) -> None:
    """Test that EDAReportGenerator creates all expected plot files."""
    generator = EDAReportGenerator(output_dir=str(tmp_path))
    generator.generate_all(sample_df)

    expected_files = [
        "class_distribution.png",
        "contract_analysis.png",
        "internet_service_analysis.png",
        "tech_support_analysis.png",
        "payment_method_analysis.png",
        "monthly_charges_vs_churn.png",
        "tenure_vs_churn.png",
    ]

    for filename in expected_files:
        assert (tmp_path / filename).exists(), f"{filename} was not generated."


def test_eda_report_generator_missing_columns(
    tmp_path: pathlib.Path, sample_df: pd.DataFrame
) -> None:
    """Test that EDAReportGenerator handles missing optional columns gracefully."""
    generator = EDAReportGenerator(output_dir=str(tmp_path))
    df_missing = sample_df.drop(columns=["Contract", "MonthlyCharges"])

    generator.generate_all(df_missing)

    assert (tmp_path / "class_distribution.png").exists()
    assert not (tmp_path / "contract_analysis.png").exists()
    assert not (tmp_path / "monthly_charges_vs_churn.png").exists()
    assert (tmp_path / "internet_service_analysis.png").exists()
