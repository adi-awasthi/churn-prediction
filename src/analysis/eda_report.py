"""EDA Reporting Module.

This module generates exploratory data analysis (EDA) plots
and saves them as PNG files for use in the Streamlit application.
"""

import logging
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Use non-interactive backend
matplotlib.use("Agg")

from src.utils.config import TARGET_COLUMN  # noqa: E402

logger = logging.getLogger(__name__)


class EDAReportGenerator:
    """Generates and saves EDA visualizations."""

    def __init__(self, output_dir: str = "reports"):
        """Initialize the EDA generator with a target output directory."""
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._set_style()

    def _set_style(self) -> None:
        """Set the plotting style based on the initial EDA notebook."""
        plt.style.use("ggplot")
        sns.set_theme(style="whitegrid", context="talk", palette="Set2")

    def _save_and_close(self, filename: str) -> None:
        """Save the current matplotlib figure and close it."""
        filepath = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()
        logger.debug("Saved report: %s", filepath)

    def generate_all(self, df: pd.DataFrame) -> None:
        """Generate all required EDA plots and save them."""
        logger.info("Generating EDA reports...")

        self.plot_class_distribution(df)

        if "Contract" in df.columns:
            self.plot_contract_analysis(df)

        if "InternetService" in df.columns:
            self.plot_internet_service_analysis(df)

        if "TechSupport" in df.columns:
            self.plot_tech_support_analysis(df)

        if "PaymentMethod" in df.columns:
            self.plot_payment_method_analysis(df)

        if "MonthlyCharges" in df.columns:
            self.plot_monthly_charges_vs_churn(df)

        if "tenure" in df.columns:
            self.plot_tenure_vs_churn(df)

        logger.info("EDA reports generation completed.")

    def plot_class_distribution(self, df: pd.DataFrame) -> None:
        """Generate and save the class distribution plot."""
        plt.figure(figsize=(8, 6))
        sns.countplot(data=df, x=TARGET_COLUMN)
        plt.title("Class Distribution")
        self._save_and_close("class_distribution.png")

    def plot_contract_analysis(self, df: pd.DataFrame) -> None:
        """Generate and save the contract analysis plot."""
        plt.figure(figsize=(10, 6))
        sns.countplot(data=df, x="Contract", hue=TARGET_COLUMN)
        plt.title("Contract Analysis vs Churn")
        self._save_and_close("contract_analysis.png")

    def plot_internet_service_analysis(self, df: pd.DataFrame) -> None:
        """Generate and save the internet service analysis plot."""
        plt.figure(figsize=(10, 6))
        sns.countplot(data=df, x="InternetService", hue=TARGET_COLUMN)
        plt.title("Internet Service Analysis vs Churn")
        self._save_and_close("internet_service_analysis.png")

    def plot_tech_support_analysis(self, df: pd.DataFrame) -> None:
        """Generate and save the tech support analysis plot."""
        plt.figure(figsize=(10, 6))
        sns.countplot(data=df, x="TechSupport", hue=TARGET_COLUMN)
        plt.title("Tech Support Analysis vs Churn")
        self._save_and_close("tech_support_analysis.png")

    def plot_payment_method_analysis(self, df: pd.DataFrame) -> None:
        """Generate and save the payment method analysis plot."""
        plt.figure(figsize=(12, 6))
        sns.countplot(data=df, x="PaymentMethod", hue=TARGET_COLUMN)
        plt.title("Payment Method Analysis vs Churn")
        plt.xticks(rotation=45, ha="right")
        self._save_and_close("payment_method_analysis.png")

    def plot_monthly_charges_vs_churn(self, df: pd.DataFrame) -> None:
        """Generate and save the monthly charges vs churn plot."""
        plt.figure(figsize=(10, 6))
        sns.histplot(
            data=df, x="MonthlyCharges", hue=TARGET_COLUMN, multiple="stack", bins=30
        )
        plt.title("Monthly Charges vs Churn")
        self._save_and_close("monthly_charges_vs_churn.png")

    def plot_tenure_vs_churn(self, df: pd.DataFrame) -> None:
        """Generate and save the tenure vs churn plot."""
        plt.figure(figsize=(10, 6))
        sns.histplot(data=df, x="tenure", hue=TARGET_COLUMN, multiple="stack", bins=30)
        plt.title("Tenure vs Churn")
        self._save_and_close("tenure_vs_churn.png")
