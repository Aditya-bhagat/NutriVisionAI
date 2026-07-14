from __future__ import annotations

import streamlit as st

from frontend.utils.session import update_page


# ---------------------------------------------------------
# Navigation Items
# ---------------------------------------------------------

PAGES = [
    "🏠 Dashboard",
    "📜 Meal History",
    "📊 Analytics",
    "🧮 BMI Calculator",
    "💧 Water Intake",
    "⚙️ Settings",
]


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

def show_sidebar() -> str:
    """
    Render the application sidebar.

    Returns
    -------
    str
        Currently selected page.
    """

    with st.sidebar:

        st.markdown("# 🍽️ NutriVision AI")
        st.caption("Smart Nutrition Assistant")

        st.divider()

        selected_page = st.radio(
            "Navigation",
            PAGES,
            index=0,
            label_visibility="collapsed",
        )

        update_page(selected_page)

        st.divider()

        st.subheader("🤖 AI Model")

        st.metric(
            "Model",
            "EfficientNet V2-S",
        )

        st.metric(
            "Accuracy",
            "91.78%",
        )

        st.metric(
            "Classes",
            "20 Foods",
        )

        st.divider()

        st.subheader("📈 Project")

        st.write("Version: **1.0.0**")
        st.write("Backend: **PyTorch**")
        st.write("Frontend: **Streamlit**")
        st.write("Database: **SQLite (Upcoming)**")

        st.divider()

        st.info(
            "💡 Upload a food image to receive "
            "AI-powered nutrition analysis."
        )

    return selected_page