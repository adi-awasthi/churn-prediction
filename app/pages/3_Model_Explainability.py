"""Explainability page for ChurnSense AI."""

import streamlit as st
from app.components.charts import render_dataframe, render_image
from app.components.sidebar import render_sidebar
from src.utils.paths import GLOBAL_IMPORTANCE_CSV_PATH, SHAP_BAR_PATH, SHAP_SUMMARY_PATH

st.set_page_config(
    page_title="Model Explainability - ChurnSense AI", page_icon="💡", layout="wide"
)


def main() -> None:
    """Docstring for main."""
    render_sidebar()

    st.title("Model Explainability (SHAP)")
    st.markdown(
        """
        This page leverages SHAP (SHapley Additive exPlanations) to explain the output
        of our
        machine learning model. It provides global insights into which features matter
        most
        across the entire dataset.
        """
    )

    st.divider()

    st.subheader("Global Feature Importance (Absolute Impact)")
    st.markdown(
        "Average magnitude of each feature's impact on the model's predictions."
    )
    render_dataframe(GLOBAL_IMPORTANCE_CSV_PATH)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("SHAP Feature Importance (Bar)")
        st.markdown("Visually ranking features by their average absolute SHAP value.")
        render_image(
            SHAP_BAR_PATH, caption="SHAP Feature Importance", use_column_width=True
        )

    with col2:
        st.subheader("SHAP Summary Plot")
        st.markdown(
            """
            Shows the distribution of impact for each feature.
            - **Color**: Feature value (Red = High, Blue = Low)
            - **X-axis**: Impact on prediction (Right = Increases churn risk)
            """
        )
        render_image(SHAP_SUMMARY_PATH, caption="SHAP Summary", use_column_width=True)


if __name__ == "__main__":
    main()
