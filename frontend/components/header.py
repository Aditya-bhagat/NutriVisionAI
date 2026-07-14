"""
frontend/components/header.py

Header component for NutriVision AI.

Displays the application branding and welcome banner.

Author: Aditya Bhagat
Project: NutriVision AI
"""

from __future__ import annotations

import streamlit as st


def show_header() -> None:
    """
    Display the main application header.
    """

    st.markdown(
        """
        <div class="hero-container">

            <div class="hero-left">

                <h1 class="hero-title">
                    🍽️ NutriVision AI
                </h1>

                <p class="hero-subtitle">
                    Smart Food Recognition & Nutrition Analysis
                </p>

            </div>

            <div class="hero-right">

                <span class="hero-badge">
                    🤖 AI Powered
                </span>

            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


def show_page_heading(title: str, subtitle: str = "") -> None:
    """
    Display a section heading for pages.

    Parameters
    ----------
    title : str
        Page title.

    subtitle : str
        Optional description.
    """

    st.markdown(f"## {title}")

    if subtitle:
        st.caption(subtitle)


def show_section(title: str) -> None:
    """
    Display a reusable section title.

    Parameters
    ----------
    title : str
        Section heading.
    """

    st.markdown(f"### {title}")