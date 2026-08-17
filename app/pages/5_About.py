"""About page for ChurnSense AI."""

import streamlit as st
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="About - ChurnSense AI", page_icon="ℹ️", layout="wide")


def main() -> None:
    """Docstring for main."""
    render_sidebar()

    st.title("About ChurnSense AI")

    st.markdown(
        """
        **ChurnSense AI** was built to demonstrate a production-ready machine
        learning lifecycle,
        bridging the gap between raw data and actionable, explainable insights.
        """
    )

    with st.expander("Motivation", expanded=True):
        st.markdown(
            """
            Customer churn is a critical metric for subscription-based businesses.
        Identifying
            at-risk customers allows businesses to take proactive measures (e.g.,
        targeted
            discounts or outreach) to retain them. This project aims to provide not just
            accurate predictions, but also *explainability*, so stakeholders understand
        *why*
            a customer is at risk.
            """
        )

    with st.expander("Architecture & Pipeline"):
        st.markdown(
            """
            The project enforces strict separation of concerns:

            1. **Data Layer**: Clean and reproducible preprocessing (`src/data/`).
            2. **Modeling Layer**: Robust pipeline creation and model selection
           (`src/models/`).
            3. **Inference Backend**: The `PredictionService` and `SHAPExplainer` act as
           decoupled microservices.
            4. **Frontend**: This Streamlit application serves only as the UI,
           calling the backend for all heavy lifting.

            No machine learning training or data fitting occurs within the Streamlit
        codebase.
            """
        )

    with st.expander("Folder Structure"):
        st.code(
            """
            ChurnSense-AI/
            ├── app/                    # Streamlit frontend application
            │   ├── assets/             # CSS and images
            │   ├── components/         # Reusable UI widgets
            │   ├── pages/              # Multi-page application scripts
            │   └── Home.py             # Entry point
            ├── data/                   # Raw and processed datasets
            ├── models/                 # Saved joblib models and metadata
            ├── reports/                # Evaluation metrics and SHAP plots
            ├── src/                    # ML Backend source code
            │   ├── data/               # Preprocessing pipelines
            │   ├── models/             # Training, evaluation, explanation services
            │   ├── utils/              # Configuration and logging
            │   └── train_pipeline.py   # Core training orchestrator
            └── tests/                  # Pytest unit tests
            """,
            language="text",
        )

    with st.expander("Technologies Used"):
        st.markdown(
            """
            - **Python 3**
            - **Scikit-Learn** & **XGBoost** (Modeling)
            - **Pandas** & **NumPy** (Data processing)
            - **SHAP** (Explainable AI)
            - **Streamlit** (Frontend UI)
            - **Pytest** (Unit testing)
            """
        )

    with st.expander("Future Work"):
        st.markdown(
            """
            - **FastAPI Integration**: Exposing the `PredictionService` via REST
          endpoints.
            - **Dockerization**: Containerizing the frontend and backend for seamless
          deployment.
            - **Automated Retraining**: Setting up a cron job or Airflow DAG to retrain
          the model periodically.
            """
        )

    st.divider()
    st.markdown(
        "👨‍💻 **GitHub Repository**: [Placeholder Link](https://github.com/placeholder/ChurnSense-AI)"
    )


if __name__ == "__main__":
    main()
