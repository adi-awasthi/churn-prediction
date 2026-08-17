import logging
import time
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from src.models.predict import PredictionService

from api.dependencies import get_prediction_service
from api.schemas import CustomerData, PredictionResponse

router = APIRouter(prefix="/predict", tags=["Prediction"])
logger = logging.getLogger(__name__)


@router.post("", response_model=PredictionResponse)
async def predict_single(
    customer: CustomerData,
    prediction_service: Annotated[PredictionService, Depends(get_prediction_service)],
):
    """Predict churn for a single customer."""
    start_time = time.perf_counter()

    # Convert Pydantic model to DataFrame
    df_customer = pd.DataFrame([customer.model_dump()])

    try:
        result = prediction_service.predict(df_customer)
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve)) from ve
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(
            status_code=500, detail="Internal server error during prediction."
        ) from e

    latency = (time.perf_counter() - start_time) * 1000
    logger.info(f"Single prediction computed in {latency:.2f} ms")

    return PredictionResponse(
        prediction=result["prediction"],
        label=result["label"],
        probability=result["probability"],
    )


@router.post("/batch", response_model=list[PredictionResponse])
async def predict_batch(
    customers: list[CustomerData],
    prediction_service: Annotated[PredictionService, Depends(get_prediction_service)],
):
    """Predict churn for a batch of customers."""
    start_time = time.perf_counter()

    # Convert list of Pydantic models to DataFrame
    df_customers = pd.DataFrame([c.model_dump() for c in customers])

    try:
        results_df = prediction_service.predict_batch(df_customers)
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve)) from ve
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(
            status_code=500, detail="Internal server error during batch prediction."
        ) from e

    responses = [
        PredictionResponse(
            prediction=row["prediction"],
            label=row["label"],
            probability=row["probability"],
        )
        for _, row in results_df.iterrows()
    ]

    latency = (time.perf_counter() - start_time) * 1000
    logger.info(
        f"Batch prediction ({len(customers)} records) computed in {latency:.2f} ms"
    )

    return responses
