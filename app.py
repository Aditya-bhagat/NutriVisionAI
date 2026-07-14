from __future__ import annotations
from pathlib import Path

import streamlit as st

# -----------------------------
# Utilities
# -----------------------------
from frontend.utils.helpers import load_css
from frontend.utils.session import initialize_session

from frontend.components.sidebar import show_sidebar
from frontend.components.footer import show_footer

from frontend.pages.dashboard import show_dashboard
from frontend.pages.history import show_history
from frontend.pages.bmi import show_bmi
from frontend.pages.settings import show_settings
from frontend.database.database import init_database
# -----------------------------
# AI Prediction
# -----------------------------
from models.predict import predict_image


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="NutriVision AI",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# MAIN APPLICATION
# ==========================================================

def main() -> None:
    """
    Main application workflow.
    """

    # -----------------------------
    # Initialize Session
    # -----------------------------
    initialize_session()
    init_database()
    # -----------------------------
    # Load CSS
    # -----------------------------
    css_path = Path(__file__).parent / "styles" / "style.css"
    load_css(css_path)

    # -----------------------------
    # Sidebar
    # -----------------------------
    current_page = show_sidebar()

    # ======================================================
    # DASHBOARD
    # ======================================================
    if current_page == "🏠 Dashboard":
        show_dashboard()

    elif current_page == "📜 Meal History":
        show_history()

    elif current_page == "📊 Analytics":
        st.title("📊 Analytics")
        st.info("Coming Soon...")

    elif current_page == "🧮 BMI Calculator":
        show_bmi()

    elif current_page == "💧 Water Intake":
        st.title("💧 Water Intake")
        st.info("Coming Soon...")

    elif current_page == "⚙️ Settings":
        show_settings()

        st.title("⚙️ Settings")
        st.info("Coming Soon...")

    # -----------------------------
    # Footer
    # -----------------------------
    show_footer()


# ==========================================================
# RUN APPLICATION
# ==========================================================

if __name__ == "__main__":
    main()