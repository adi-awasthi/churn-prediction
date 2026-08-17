"""Data loading utilities for the Telco Customer Churn dataset."""

from pathlib import Path

import pandas as pd

# Project root: two levels up from this file (src/data/loader.py -> project root)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

_DEFAULT_DATA_PATH = (
    _PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)


def load_data(path: Path | None = None) -> pd.DataFrame:
    """Load the Telco Customer Churn dataset from a CSV file.

    Args:
    ----
        path: Optional path to the CSV file. Defaults to
              ``data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv``
              relative to the project root.

    Returns:
    -------
        Raw DataFrame with all original columns.

    Raises:
    ------
        FileNotFoundError: If the dataset file does not exist at the
            resolved path.

    """
    data_path = path or _DEFAULT_DATA_PATH

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {data_path}\n"
            f"Please place the Telco Customer Churn CSV in: "
            f"{data_path.parent}"
        )

    return pd.read_csv(data_path)
