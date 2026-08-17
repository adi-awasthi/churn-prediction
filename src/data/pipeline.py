"""Sklearn preprocessing pipeline for the Telco Customer Churn dataset.

Defines the ColumnTransformer that handles numerical scaling
and categorical one-hot encoding as a single reusable pipeline.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def get_preprocessing_pipeline() -> ColumnTransformer:
    """Build and return a fresh, unfitted preprocessing pipeline.

    Returns a new ColumnTransformer on every call so that each
    training run starts from a clean, unfitted state.

    Feature lists are imported from ``src.utils.config`` to maintain
    a single source of truth.

    Returns
    -------
        ColumnTransformer with numerical scaling and categorical encoding.

    """
    numeric_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first",
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
