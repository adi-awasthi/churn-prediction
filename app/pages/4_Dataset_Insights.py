"""Dataset Insights page for ChurnSense AI."""

import pathlib

import streamlit as st
from app.components.sidebar import render_sidebar

st.set_page_config(
    page_title="Dataset Insights - ChurnSense AI", page_icon="📈", layout="wide"
)


def main() -> None:
    """Docstring for main."""
    render_sidebar()

    st.title("Dataset Insights & Exploratory Data Analysis (EDA)")
    st.markdown(
        """
        Review the characteristics of the training dataset. These insights
        highlight core
        business drivers for customer churn based on historical data.

        *Note: This page reads existing reports/images and does not recompute EDA
        dynamically
        to ensure application performance.*
        """
    )

    st.divider()

    reports_dir = pathlib.Path("reports")

    if not reports_dir.exists():
        st.warning(
            "The reports directory does not exist. Please run the "
            "training pipeline to generate EDA reports."
        )
    else:
        report_files = sorted(reports_dir.glob("*.png"))
        if not report_files:
            st.warning(
                "No visual reports found in the reports directory. "
                "Please run the training pipeline."
            )
        else:
            for report_file in report_files:
                title = report_file.stem.replace("_", " ").title()
                st.subheader(title)
                st.image(str(report_file))

    st.divider()

    st.subheader("Business Recommendations (Placeholder)")
    st.markdown(
        """
        Based on the data, consider the following strategies:
        - **Incentivize long-term contracts**: Customers on month-to-month
          contracts show the highest churn rates.
        - **Promote Tech Support**: Customers with Fiber Optic service
          but no tech support are at elevated risk.
        - **Review Electronic Check Payments**: This payment method
          correlates with higher churn; consider automatic billing options.
        """
    )


if __name__ == "__main__":
    main()
