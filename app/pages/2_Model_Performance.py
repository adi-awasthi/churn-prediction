"""Model Performance page for ChurnSense AI."""

import streamlit as st
from app.components.charts import render_dataframe, render_image
from app.components.sidebar import render_sidebar
from src.utils.paths import METRICS_CSV_PATH

st.set_page_config(
    page_title="Model Performance - ChurnSense AI", page_icon="📊", layout="wide"
)


def main() -> None:
    """Docstring for main."""
    render_sidebar()

    st.title("Model Performance Metrics")
    st.markdown(
        """
        Review the offline evaluation metrics of the model. These metrics were captured
        during the training pipeline using a hold-out test set. No retraining occurs
        here.
        """
    )

    st.divider()

    st.subheader("Model Comparison Table")
    st.markdown(
        "Metrics sorted by ROC AUC. The top model is currently active in the "
        "PredictionService."
    )
    render_dataframe(METRICS_CSV_PATH)

    st.divider()

    st.subheader("Evaluation Artifacts")
    st.markdown(
        """
        *Note: The ROC Curve, Precision-Recall Curve, and Confusion Matrix visual
        artifacts
        were not generated during the standard training pipeline. They will appear
        here once
        the training pipeline is updated to export them.*
        """
    )

    from src.utils.paths import REPORTS_DIR

    col1, col2 = st.columns(2)

    with col1:
        render_image(
            REPORTS_DIR / "confusion_matrix.png",
            caption="Confusion Matrix",
            use_column_width=True,
        )
        render_image(
            REPORTS_DIR / "roc_curve.png", caption="ROC Curve", use_column_width=True
        )

    with col2:
        render_image(
            REPORTS_DIR / "precision_recall_curve.png",
            caption="Precision-Recall Curve",
            use_column_width=True,
        )
        # We don't have feature importance plotted here, we use SHAP for that
    # in the Explainability page.
    # So we can just leave this space blank or show a message.


if __name__ == "__main__":
    main()
