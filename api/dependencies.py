import logging
from functools import lru_cache

from src.models.explain import SHAPExplainer
from src.models.predict import PredictionService

logger = logging.getLogger(__name__)


@lru_cache
def get_prediction_service() -> PredictionService:
    """Dependency injection for PredictionService.

    Using lru_cache ensures the model is loaded from disk exactly once
    and reused across all requests in the worker.
    """
    logger.info("Initializing PredictionService dependency...")
    return PredictionService()


@lru_cache
def get_explainer_service() -> SHAPExplainer:
    """Dependency injection for SHAPExplainer.

    Like the PredictionService, this caches the explainer and fits the
    background data once per worker.
    """
    logger.info("Initializing SHAPExplainer dependency...")
    explainer = SHAPExplainer()

    # We must fit background data for SHAP to work on predictions.
    # In a fully production system, this could be pre-computed and saved,
    # or the data loader could be injected. For this API, we will load
    # the dataset here exactly once.
    try:
        from src.data.loader import load_data
        from src.data.preprocess import DataPreprocessor
        from src.utils.config import TARGET_COLUMN

        df_raw = load_data()
        df_clean = DataPreprocessor().preprocess(df_raw)
        X_train = df_clean.drop(columns=[TARGET_COLUMN])

        # We sample 100 points for background to balance speed and accuracy
        # during the API initialization phase.
        explainer.fit_background(
            X_train.sample(min(100, len(X_train)), random_state=42)
        )
        logger.info("SHAPExplainer background fitted successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize SHAPExplainer background data: {e}")
        # We do not raise here so the API can still start;
        # however, explain endpoints will fail gracefully by the explainer itself.

    return explainer
