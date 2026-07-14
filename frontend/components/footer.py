from __future__ import annotations

import datetime

import streamlit as st


APP_NAME = "NutriVision AI"
VERSION = "v1.0.0"
MODEL = "EfficientNet V2-S"
FRAMEWORK = "PyTorch"


def show_footer() -> None:
    """
    Render the application footer.
    """

    current_year = datetime.datetime.now().year

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.caption(f"🍽️ {APP_NAME}")
        st.caption(f"Version: {VERSION}")

    with col2:
        st.caption(f"🤖 AI Model: {MODEL}")
        st.caption(f"⚡ Framework: {FRAMEWORK}")

    with col3:
        st.caption("Developed by")
        st.caption("Aditya Bhagat")

    st.markdown(
        f"""
        <div style="text-align:center;
                    color:#888888;
                    font-size:13px;
                    padding-top:15px;
                    padding-bottom:10px;">

            © {current_year} NutriVision AI
            <br>
            Smart Food Recognition & Nutrition Analysis

        </div>
        """,
        unsafe_allow_html=True,
    )