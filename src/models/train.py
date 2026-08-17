"""Model training utilities for ChurnSense AI."""

import logging

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.utils.config import RANDOM_STATE

logger = logging.getLogger(__name__)


def get_models() -> dict[str, object]:
    """Return a dictionary of fresh, unfitted model instances.

    Each call creates new instances to ensure clean state across
    training runs. All models use ``RANDOM_STATE`` from config for
    reproducibility.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        ),
    }


class ModelTrainer:
    """Builds sklearn pipelines and trains multiple classifiers.

    Wraps each model with a preprocessing step so that the full
    transform-then-predict workflow is captured in a single
    fitted ``Pipeline`` object.
    """

    def __init__(self, preprocessor: ColumnTransformer) -> None:
        """Docstring for __init__."""
        self.preprocessor = preprocessor

    def build_pipeline(self, model: object) -> Pipeline:
        """Create an sklearn Pipeline with preprocessing and a classifier.

        Args:
        ----
            model: An unfitted sklearn-compatible estimator.

        Returns:
        -------
            An unfitted Pipeline ready for ``.fit()``.

        """
        return Pipeline(
            steps=[
                ("preprocessor", self.preprocessor),
                ("classifier", model),
            ]
        )

    def train_model(
        self,
        model: object,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Pipeline:
        """Fit a single model inside a preprocessing pipeline.

        Args:
        ----
            model: An unfitted sklearn-compatible estimator.
            X_train: Training feature matrix.
            y_train: Training target vector.

        Returns:
        -------
            A fitted Pipeline.

        """
        pipeline = self.build_pipeline(model)
        pipeline.fit(X_train, y_train)

        return pipeline

    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> dict[str, Pipeline]:
        """Train all models defined in ``get_models()``.

        Args:
        ----
            X_train: Training feature matrix.
            y_train: Training target vector.

        Returns:
        -------
            Dictionary mapping model names to fitted Pipelines.

        """
        trained: dict[str, Pipeline] = {}

        for name, model in get_models().items():
            logger.info("Training: %s", name)
            trained[name] = self.train_model(model, X_train, y_train)

        return trained
