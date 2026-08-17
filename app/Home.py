"""Home page for the ChurnSense AI Streamlit application."""

import sys
from pathlib import Path

import streamlit as st

# Ensure the root of the project is in the Python path
# so that `src.*` imports work properly when running `streamlit run app/Home.py`
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

st.set_page_config(
    page_title="ChurnSense AI",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

from app.components.sidebar import render_sidebar  # noqa: E402


def main() -> None:
    """Render the Home page."""
    render_sidebar()

    st.title("Welcome to ChurnSense AI")

    st.markdown(
        """
        **ChurnSense AI** is a production-grade machine learning application
        designed to predict
        customer churn and provide deep, explainable insights into customer behavior.

        ### 🚀 Application Features
        - **Predict (Real-time inference)**: Enter customer data to receive
          a churn probability and risk level.
        - **Model Performance**: Review the robust evaluation metrics
          (ROC AUC, Precision, Recall) of our backend classifier.
        - **Explainability**: Understand *why* the model makes its decisions
          using SHAP (SHapley Additive exPlanations).
        - **Dataset Insights**: Review the Exploratory Data Analysis (EDA)
          of our training data.

        ### 🏗️ Architecture
        Our system is built with a decoupled architecture to ensure
        scalability and reliability:
        """
    )

    st.info(
        "**Training Pipeline** ➔ **Saved Pipeline (joblib)** ➔ "
        "**PredictionService Backend** ➔ **Streamlit UI**"
    )

    st.markdown(
        """
        ### 👈 Get Started
        Use the sidebar on the left to navigate through the application.
        """
    )


if __name__ == "__main__":
    main()
