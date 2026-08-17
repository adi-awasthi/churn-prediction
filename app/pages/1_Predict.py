"""Prediction page for ChurnSense AI."""

import streamlit as st
from app.components.charts import render_image
from app.components.metrics import render_prediction_metrics, render_shap_contributions
from app.components.prediction_form import render_prediction_form
from app.components.sidebar import render_sidebar
from src.models.explain import SHAPExplainer
from src.models.predict import PredictionService
from src.utils.paths import SHAP_WATERFALL_PATH

st.set_page_config(page_title="Predict - ChurnSense AI", page_icon="🔮", layout="wide")


# Use cached backend services
@st.cache_resource
def get_prediction_service() -> PredictionService:
    """Docstring for get_prediction_service."""
    return PredictionService()


@st.cache_resource
def get_explainer() -> SHAPExplainer:
    """Docstring for get_explainer."""
    explainer = SHAPExplainer()
    try:
        from src.data.loader import load_data
        from src.data.preprocess import DataPreprocessor
        from src.utils.config import TARGET_COLUMN

        df_raw = load_data()
        df_clean = DataPreprocessor().preprocess(df_raw)
        X_train = df_clean.drop(columns=[TARGET_COLUMN])
        # Fit on a tiny subset for speed in the app
        explainer.fit_background(X_train.sample(50, random_state=42))
    except Exception as e:
        st.warning(f"Failed to fit explainer background: {e}")
    return explainer


def main() -> None:
    """Docstring for main."""
    render_sidebar()

    st.title("Customer Churn Prediction")
    st.markdown(
        "Enter the customer details below to predict their likelihood of churning."
    )

    df_customer = render_prediction_form()

    if df_customer is not None:
        st.divider()

        try:
            # Execute prediction using the independent backend service
            with st.spinner("Analyzing customer profile..."):
                predictor = get_prediction_service()
                result = predictor.predict(df_customer)

            render_prediction_metrics(result["probability"], result["prediction"])

            # Execute explanation
            st.divider()
            with st.spinner("Generating AI explanation (SHAP)..."):
                explainer = get_explainer()

                # We need to make sure the explainer has fitted its background data
                # first.
                # In a real production setup, we'd either load a pre-computed explainer
                # or fit it once at startup. For this demo, we'll try to explain.
                # If it raises an error about not being fitted, we can gracefully
                # handle it.
                try:
                    explanation = explainer.explain_instance(df_customer)

                    render_shap_contributions(
                        explanation["top_positive_features"],
                        explanation["top_negative_features"],
                    )

                    with st.expander("View SHAP Waterfall Plot"):
                        try:
                            # Generate a fresh waterfall plot for this specific customer
                            explainer.generate_waterfall_plot(df_customer)
                            render_image(
                                SHAP_WATERFALL_PATH,
                                caption="SHAP Waterfall (Single Customer)",
                                use_column_width=True,
                            )
                        except Exception as e:
                            st.warning(f"Could not generate waterfall plot: {e}")

                except ValueError as ve:
                    if "Explainer not fitted" in str(ve):
                        st.info(
                            "SHAP explanations are currently unavailable\n"
                            "(background not fitted). Run the full pipeline\n"
                            "to generate background data."
                        )
                    else:
                        raise

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")


if __name__ == "__main__":
    main()
