"""Data cleaning and preprocessing for the Telco Customer Churn dataset."""

import logging

import pandas as pd

from src.utils.config import TARGET_COLUMN

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Cleans the raw Telco Customer Churn dataset.

    Handles type conversions, missing values, column removal, and
    target encoding in a reproducible sequence via the ``preprocess``
    method.
    """

    def clean_total_charges(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert ``TotalCharges`` from string to numeric.

        Rows with whitespace-only values are coerced to NaN so they
        can be dropped in the next step.
        """
        df = df.copy()

        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce",
        )

        return df

    def remove_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop rows containing any NaN values and reset the index."""
        initial_count = len(df)
        df = df.dropna().reset_index(drop=True)

        dropped = initial_count - len(df)
        if dropped > 0:
            logger.info("Dropped %d rows with missing values.", dropped)

        return df

    def drop_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove the ``customerID`` column (not useful for modeling)."""
        return df.drop(columns=["customerID"])

    def encode_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map the target column from Yes/No strings to 1/0 integers.

        Raises
        ------
            ValueError: If unmapped values (NaN after mapping) are found
                in the target column, indicating unexpected data.

        """
        df = df.copy()

        df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})

        if df[TARGET_COLUMN].isna().any():
            nan_count = df[TARGET_COLUMN].isna().sum()
            raise ValueError(
                f"Unexpected values in '{TARGET_COLUMN}' column produced "
                f"{nan_count} NaN(s) after mapping. "
                f"Expected only 'Yes' and 'No'."
            )

        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

        return df

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the full cleaning pipeline in sequence.

        Steps:
            1. Convert ``TotalCharges`` to numeric
            2. Drop rows with missing values
            3. Remove ``customerID``
            4. Encode target column as 0/1
        """
        df = self.clean_total_charges(df)
        df = self.remove_missing(df)
        df = self.drop_columns(df)
        df = self.encode_target(df)

        return df
