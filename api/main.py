import logging
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from src.utils.logger import setup_logging
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.routers import explanation, health, metadata, prediction

# Ensure root logger is configured
setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ChurnSense AI REST API",
    description=(
        "Production REST API for ChurnSense AI Explainable Machine Learning Model."
    ),
    version="0.1.0",
)

# Include routers
app.include_router(health.router)
app.include_router(metadata.router)
app.include_router(prediction.router)
app.include_router(explanation.router)

# --- Global Exception Handlers ---


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle Pydantic validation errors globally."""
    logger.warning(
        f"Validation error on {request.method} {request.url.path}: {exc.errors()}"
    )
    return JSONResponse(
        status_code=422,
        content={"detail": "Input validation failed.", "errors": exc.errors()},
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Handle standard HTTP exceptions."""
    logger.warning(
        f"HTTP Error {exc.status_code} on {request.method} "
        f"{request.url.path}: {exc.detail}"
    )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught 500 errors."""
    logger.error(
        f"Unhandled exception on {request.method} {request.url.path}: {exc}",
        exc_info=True,
    )
    return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})


# --- Middleware ---


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Middleware to log every request and its latency."""
    start_time = time.perf_counter()

    # Process request
    response = await call_next(request)

    latency = (time.perf_counter() - start_time) * 1000

    # Don't clutter logs with successful health checks
    if request.url.path in ["/health", "/"] and response.status_code == 200:
        return response

    logger.info(
        f"{request.method} {request.url.path} "
        f"- Status: {response.status_code} - Latency: {latency:.2f} ms"
    )

    return response
