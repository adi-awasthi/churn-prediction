"""Component for rendering charts and images securely."""

from pathlib import Path

import streamlit as st
from PIL import Image


def render_image(
    image_path: Path, caption: str = "", use_column_width: bool = True
) -> None:
    """Render an image if it exists, otherwise display a fallback message.

    Args:
    ----
        image_path: Path to the image file.
        caption: Caption to display below the image.
        use_column_width: Whether to stretch the image to column width.

    """
    if image_path.exists():
        try:
            img = Image.open(image_path)
            st.image(img, caption=caption, use_container_width=use_column_width)
        except Exception as e:
            st.error(f"Failed to load image at {image_path.name}: {e}")
    else:
        st.info(
            f"Visual report for **{caption}** is currently "
            "unavailable (file not found)."
        )


def render_dataframe(df_path: Path) -> None:
    """Render a CSV file as a dataframe if it exists.

    Args:
    ----
        df_path: Path to the CSV file.

    """
    if df_path.exists():
        import pandas as pd

        try:
            df = pd.read_csv(df_path)
            st.dataframe(df, use_container_width=True)
        except Exception as e:
            st.error(f"Failed to load data from {df_path.name}: {e}")
    else:
        st.info("Data report is currently unavailable (file not found).")
