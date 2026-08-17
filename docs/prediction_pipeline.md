# Prediction Pipeline

The prediction pipeline in `src/models/predict.py` serves as the robust backend for inference, entirely decoupled from any user interface.

## Core Features
- **Dynamic Feature Validation**: Automatically infers the expected feature schema from `src.utils.config` and validates incoming data.
- **Robust Error Handling**: Instead of passing raw data to `sklearn` and allowing it to crash with obscure errors, `PredictionService` validates column counts, types, and categorical constraints proactively, raising clear `ValueError`s.
- **Pipeline Integration**: By loading the serialized `joblib` model, it runs raw data through the exact same imputation and scaling logic used during training.
- **Support for Batch & Single Inferences**: Exposes `predict(single_customer)` and `predict_batch(dataframe)` methods.

## Usage in Interfaces
Streamlit (and in the future, FastAPI) only instantiates `PredictionService`. No preprocessing logic exists in the UI code, preventing data drift and ensuring reproducible predictions.
