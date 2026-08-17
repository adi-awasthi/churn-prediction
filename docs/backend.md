# Backend Architecture

The backend of ChurnSense AI encompasses everything inside the `src/` directory. It is responsible for data ingestion, preprocessing, model training, evaluation, and explainability.

## Core Design Principles
1. **Decoupled Preprocessing**: Data transformations (imputation, scaling, one-hot encoding) are encapsulated within a `sklearn.pipeline.Pipeline`. This ensures the exact same transformations are applied during training and inference.
2. **Reproducibility**: Magic numbers and column names are centralized in `src/utils/config.py`.
3. **Artifact Generation**: The pipeline automatically generates plots and serializes models without manual intervention.

## Pipeline Flow

```mermaid
sequenceDiagram
    participant Pipeline as train_pipeline.py
    participant Data as src.data
    participant Trainer as src.models.train
    participant Eval as src.models.evaluate
    participant Persist as src.models.save
    participant Explain as src.models.explain

    Pipeline->>Data: load_data()
    Pipeline->>Data: preprocess()
    Data-->>Pipeline: X_train, X_test, y_train, y_test

    Pipeline->>Trainer: train_models()
    Trainer-->>Pipeline: Dictionary of Trained Models

    Pipeline->>Eval: evaluate_all_models()
    Eval-->>Pipeline: Metrics DataFrame

    Pipeline->>Persist: get_best_model()
    Persist-->>Pipeline: Best Pipeline Object

    Pipeline->>Persist: save_model(best_pipeline)
    Pipeline->>Eval: save_evaluation_plots()
    Pipeline->>Explain: generate_summary_plot()
```

## Directory Structure
- `src/data/`: Modules for CSV loading and ColumnTransformer construction.
- `src/models/`: Modules housing the algorithm logic (`train.py`), evaluation (`evaluate.py`), persistence (`save.py`), and SHAP integration (`explain.py` and `predict.py`).
- `src/utils/`: Globals for config, logging, and paths.
