"""Centralized configuration constants for ChurnSense AI.

All magic numbers and repeated literals are defined here so that
every module in the project references a single source of truth.
"""

# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------

RANDOM_STATE: int = 42
"""Seed used for every random operation (splits, models)."""

# ------------------------------------------------------------------
# Train / Test Split
# ------------------------------------------------------------------

TEST_SIZE: float = 0.20
"""Fraction of data reserved for the test set."""

# ------------------------------------------------------------------
# Target Column
# ------------------------------------------------------------------

TARGET_COLUMN: str = "Churn"
"""Name of the binary target column after preprocessing."""

# ------------------------------------------------------------------
# Feature Definitions
# ------------------------------------------------------------------

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
"""Columns treated as categorical (one-hot encoded).

``SeniorCitizen`` is 0/1 in the raw CSV but represents a binary
category, not a continuous value — scaling it would be incorrect.
"""

NUMERICAL_FEATURES: list[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]
"""Columns treated as numerical (standard-scaled)."""
