from typing import Annotated

from fastapi import APIRouter, Depends
from src.models.predict import PredictionService

from api.dependencies import get_prediction_service
from api.schemas import HealthResponse, RootResponse

router = APIRouter(tags=["Health"])


@router.get("/", response_model=RootResponse)
async def read_root():
    """Return basic information about the API."""
    return RootResponse(project="ChurnSense AI", status="running", version="0.1.0")


@router.get("/health", response_model=HealthResponse)
async def health_check(
    prediction_service: Annotated[PredictionService, Depends(get_prediction_service)],
):
    """Verify that the API is running and the ML model is successfully loaded."""
    model_loaded = (
        hasattr(prediction_service, "model") and prediction_service.model is not None
    )
    return HealthResponse(status="healthy", model_loaded=model_loaded)
