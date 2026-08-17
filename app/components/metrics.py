"""Component for rendering metrics cleanly."""

import streamlit as st


def render_prediction_metrics(probability: float, prediction: int) -> None:
    """Render the probability and risk level metrics.

    Args:
    ----
        probability: Float between 0 and 1 representing churn likelihood.
        prediction: Integer 0 (No) or 1 (Yes).

    """
    col1, col2 = st.columns(2)

    prob_percentage = f"{probability * 100:.1f}%"

    # Determine color and text based on risk level
    if probability > 0.7:
        risk_level = "High Risk"
        delta_color = "inverse"  # Streamlit uses inverse for red
    elif probability > 0.4:
        risk_level = "Medium Risk"
        delta_color = "off"
    else:
        risk_level = "Low Risk"
        delta_color = "normal"

    with col1:
        st.metric(
            label="Churn Probability",
            value=prob_percentage,
            delta="Predicted to Churn" if prediction == 1 else "Predicted to Retain",
            delta_color=delta_color,
        )

    with col2:
        st.metric(
            label="Customer Risk Level",
            value=risk_level,
        )


def render_shap_contributions(top_positive: list, top_negative: list) -> None:
    """Render the top SHAP contributors in columns.

    Args:
    ----
        top_positive: List of dicts with 'feature' and 'impact' (pushing towards churn).
        top_negative: List of dicts with 'feature' and 'impact' (pushing towards
        retention).

    """
    st.subheader("Key Drivers for this Prediction")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            '<p class="danger-text">⬆️ Pushing Towards Churn</p>',
            unsafe_allow_html=True,
        )
        for item in top_positive:
            st.markdown(f"- **{item['feature']}** *(+{item['impact']:.3f})*")

    with col2:
        st.markdown(
            '<p class="success-text">⬇️ Pushing Towards Retention</p>',
            unsafe_allow_html=True,
        )
        for item in top_negative:
            st.markdown(f"- **{item['feature']}** *({item['impact']:.3f})*")
