import json

from fastapi import APIRouter, HTTPException
from src.utils.paths import METADATA_PATH

router = APIRouter(tags=["Metadata"])


@router.get("/metadata")
async def get_metadata():
    """Retrieve the metadata for the currently active model."""
    if not METADATA_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Model metadata not found. Please run "
            "the training pipeline first.",
        )

    try:
        with open(METADATA_PATH, encoding="utf-8") as f:
            metadata = json.load(f)
        return metadata
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to read metadata: {e}"
        ) from e
