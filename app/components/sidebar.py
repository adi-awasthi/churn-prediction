"""Sidebar component for Streamlit application."""

from pathlib import Path

import streamlit as st
from src.models.predict import PredictionService


# Cache the metadata load so we aren't constantly reading the JSON file
@st.cache_resource
def get_metadata() -> dict:
    """Load model metadata from the PredictionService."""
    try:
        svc = PredictionService()
        return svc.get_model_info()
    except Exception:
        return {}


def render_sidebar() -> None:
    """Render the standard application sidebar."""
    logo_path = Path(__file__).parents[1] / "assets" / "logo.png"

    with st.sidebar:
        if logo_path.exists():
            st.image(str(logo_path), use_container_width=True)

        st.markdown("## ChurnSense AI")
        st.markdown("Predicting Customer Retention")

        st.divider()

        st.markdown("### Active Model")

        metadata = get_metadata()
        if metadata:
            st.caption("Model Type")
            st.markdown(f"**{metadata.get('model_name', 'Unknown')}**")

            st.caption("Version")
            st.markdown(f"**v{metadata.get('project_version', 'Unknown')}**")

            st.caption("Metric Optimized")
            st.markdown(f"**{metadata.get('evaluation_metric_used', 'Unknown')}**")

            # Format datetime
            ts = metadata.get("training_timestamp", "")
            if ts:
                st.caption("Trained On")
                st.markdown(f"**{ts[:10]}**")
        else:
            st.warning("Model metadata unavailable.")
