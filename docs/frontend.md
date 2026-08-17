# Frontend Architecture

The frontend is a multi-page application built using Streamlit. It serves as a visual wrapper around the backend services (`PredictionService` and `SHAPExplainer`).

## Core Design Principles
1. **No ML Logic in UI**: The frontend never imports `sklearn`, `xgboost`, or manipulates pipelines directly. It only interacts with the output of `src.models`.
2. **Componentization**: UI elements (forms, sidebars, metrics) are isolated in `app/components/` to keep page files clean and readable.
3. **Lazy Loading**: Visual artifacts (like the ROC curve) are loaded from disk only when the user navigates to the Performance page, keeping memory usage low.

## Application Structure

```mermaid
graph TD
    A[Home.py] --> B(1_Predict.py)
    A --> C(2_Model_Performance.py)
    A --> D(3_Model_Explainability.py)
    A --> E(4_Dataset_Insights.py)

    B -->|Instantiates| F[PredictionService]
    B -->|Instantiates| G[SHAPExplainer]

    C -->|Reads from Disk| H[reports/*.png]
    D -->|Reads from Disk| H
```

## State Management
We use `@st.cache_resource` for backend services to ensure models are not reloaded into memory on every button click. `st.session_state` is used to persist predictions between reruns.
