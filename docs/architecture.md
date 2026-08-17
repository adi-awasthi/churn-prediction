# Architecture

ChurnSense AI is designed with a decoupled architecture to ensure maintainability, scalability, and ease of testing. The repository separates the concerns of data processing, machine learning, and user interface.

## Core Principles

1. **Decoupling ML from UI**: The Streamlit frontend NEVER imports `sklearn` directly. It communicates exclusively through the `PredictionService` and `SHAPExplainer`. This allows the backend to be swapped out (e.g., behind a FastAPI service) without rewriting the frontend.
2. **Reproducibility**: `src.train_pipeline` provides a single entry point that executes the entire ML lifecycle from raw data to generating reports.
3. **Pipeline Pattern**: The `get_preprocessing_pipeline()` ensures that the exact same imputation and scaling applied during training are identically applied during inference via `joblib` serialization.

## Components

- **`src.data`**: Handles loading data and constructing the sklearn `ColumnTransformer`.
- **`src.models`**: Handles training algorithms, evaluation metrics, and the model registry (`ModelPersistence`).
- **`src.utils`**: Centralizes configuration, paths, and logging.
- **`app`**: The Streamlit application that consumes the trained artifacts.
