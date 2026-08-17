import logging
import time
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from src.models.explain import SHAPExplainer

from api.dependencies import get_explainer_service
from api.schemas import CustomerData, ExplanationResponse

router = APIRouter(prefix="/explain", tags=["Explainability"])
logger = logging.getLogger(__name__)


@router.post("", response_model=ExplanationResponse)
async def explain_single(
    customer: CustomerData,
    explainer: Annotated[SHAPExplainer, Depends(get_explainer_service)],
):
    """Generate SHAP local explanations for a single customer."""
    start_time = time.perf_counter()

    df_customer = pd.DataFrame([customer.model_dump()])

    try:
        explanation = explainer.explain_instance(df_customer)
    except ValueError as ve:
        # Expected if the explainer hasn't been fitted or if input is invalid
        logger.error(f"Explanation validation failed: {ve}")
        raise HTTPException(status_code=422, detail=str(ve)) from ve
    except Exception as e:
        logger.error(f"Explanation generation failed: {e}")
        raise HTTPException(
            status_code=500,
            detail="Internal server error during explanation generation.",
        ) from e

    latency = (time.perf_counter() - start_time) * 1000
    logger.info(f"Local explanation computed in {latency:.2f} ms")

    return ExplanationResponse(
        prediction=explanation["prediction"],
        probability=explanation["probability"],
        top_positive_features=explanation["top_positive_features"],
        top_negative_features=explanation["top_negative_features"],
    )
