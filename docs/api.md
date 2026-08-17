# REST API Architecture

The FastAPI REST backend provides programmatic access to the ML models without embedding ML logic into the API endpoints themselves.

## Core Design Principles
1. **Strict Validation**: We utilize Pydantic V2 models (`api/schemas.py`) coupled with Python's `Literal` typing to ensure categorical features match the expected training domain perfectly.
2. **Dependency Injection**: The `PredictionService` and `SHAPExplainer` are injected into endpoints using FastAPI's `Depends()`. Combined with `functools.lru_cache()`, this guarantees models are loaded into RAM exactly once per worker process.
3. **Graceful Failures**: Global exception handlers intercept Pydantic `ValidationError`s and custom backend errors, ensuring clients receive standardized 422 or 500 JSON payloads instead of stack traces.

## API Flow

```mermaid
sequenceDiagram
    participant Client
    participant Router as API Endpoint
    participant DI as Dependencies (lru_cache)
    participant Backend as ML Service (Prediction/SHAP)

    Client->>Router: POST /predict (JSON)
    Router->>Router: Validate Schema (Pydantic)
    Router->>DI: Request PredictionService

    alt Not Cached
        DI->>Backend: Initialize Service
        Backend->>DI: Return Instance
    end

    DI-->>Router: PredictionService Instance
    Router->>Backend: .predict(df)
    Backend-->>Router: Result Dict
    Router-->>Client: PredictionResponse JSON
```

## Directory Structure
- `api/main.py`: App instantiation, middleware (latency logging), and global exception handlers.
- `api/schemas.py`: Input/Output Pydantic definitions.
- `api/dependencies.py`: Caching providers for ML services.
- `api/routers/`: Separated endpoint logic (`prediction.py`, `explanation.py`, `health.py`, `metadata.py`).
