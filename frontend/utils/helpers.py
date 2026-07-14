"""
frontend/utils/helpers.py

Shared utility functions for the NutriVision AI frontend.

This module contains reusable helper functions that can be used
across all frontend components.

Author: Aditya Bhagat
Project: NutriVision AI
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Optional

import streamlit as st
from PIL import Image


# ==========================================================
# CSS
# ==========================================================

def load_css(css_file: str | Path) -> None:
    """
    Load a CSS file into the Streamlit application.

    Parameters
    ----------
    css_file : str | Path
        Path to the CSS stylesheet.
    """

    css_path = Path(css_file)

    if not css_path.exists():
        st.warning(f"CSS file not found: {css_path}")
        return

    with css_path.open("r", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True,
        )


# ==========================================================
# PAGE HEADER
# ==========================================================

def page_title(
    title: str,
    subtitle: Optional[str] = None,
    icon: str = "🍽️",
) -> None:
    """
    Display a consistent page title.

    Parameters
    ----------
    title : str
        Main page title.

    subtitle : str, optional
        Small description displayed below title.

    icon : str
        Emoji/icon displayed before title.
    """

    st.markdown(
        f"""
        <h1 style="margin-bottom:0;">
            {icon} {title}
        </h1>
        """,
        unsafe_allow_html=True,
    )

    if subtitle:
        st.caption(subtitle)


# ==========================================================
# ALERTS
# ==========================================================

def show_success(message: str) -> None:
    """Display success message."""
    st.success(message)


def show_info(message: str) -> None:
    """Display information message."""
    st.info(message)


def show_warning(message: str) -> None:
    """Display warning message."""
    st.warning(message)


def show_error(message: str) -> None:
    """Display error message."""
    st.error(message)


# ==========================================================
# IMAGE HELPERS
# ==========================================================

def image_preview(
    image: Image.Image,
    caption: str = "Uploaded Image",
) -> None:
    """
    Display an uploaded image.

    Parameters
    ----------
    image : PIL.Image.Image
        Image to display.

    caption : str
        Image caption.
    """

    st.image(
        image,
        caption=caption,
        use_container_width=True,
    )


def pil_to_bytes(image: Image.Image) -> bytes:
    """
    Convert a PIL image to bytes.

    Useful for future features like
    exporting reports or database storage.
    """

    buffer = BytesIO()

    image.save(buffer, format="PNG")

    return buffer.getvalue()


# ==========================================================
# FORMATTERS
# ==========================================================

def format_food_name(food: str) -> str:
    """
    Convert snake_case to Title Case.

    Example
    -------
    grilled_cheese_sandwich
        -> Grilled Cheese Sandwich
    """

    return food.replace("_", " ").title()


def format_confidence(confidence: float) -> str:
    """
    Format confidence value.

    Example
    -------
    96.23412
        -> 96.23%
    """

    return f"{confidence:.2f}%"


# ==========================================================
# DIVIDER
# ==========================================================

def section_divider() -> None:
    """Display a horizontal divider."""
    st.divider()