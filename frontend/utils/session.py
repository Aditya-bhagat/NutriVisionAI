"""
frontend/utils/session.py

Session state management for NutriVision AI.

This module initializes and manages all Streamlit session
variables used throughout the application.

Author: Aditya Bhagat
Project: NutriVision AI
"""

from __future__ import annotations

import streamlit as st


def initialize_session() -> None:
    """
    Initialize all Streamlit session variables.

    This function should be called once at the beginning
    of the application (inside main.py).
    """

    defaults = {

        # -----------------------------
        # Uploaded Image
        # -----------------------------
        "uploaded_image": None,

        # -----------------------------
        # Prediction Result
        # -----------------------------
        "prediction_result": None,

        # -----------------------------
        # Nutrition Information
        # -----------------------------
        "nutrition_data": None,

        # -----------------------------
        # Top-5 Predictions
        # -----------------------------
        "top5_predictions": [],

        # -----------------------------
        # Meal History (Future SQLite)
        # -----------------------------
        "meal_history": [],

        # -----------------------------
        # BMI Calculator
        # -----------------------------
        "height": 0.0,
        "weight": 0.0,
        "bmi": None,

        # -----------------------------
        # Water Intake
        # -----------------------------
        "water_goal": 3000,
        "water_intake": 0,

        # -----------------------------
        # Dashboard Statistics
        # -----------------------------
        "daily_calories": 0,
        "daily_protein": 0.0,
        "daily_carbs": 0.0,
        "daily_fat": 0.0,

        # -----------------------------
        # Navigation
        # -----------------------------
        "current_page": "Dashboard",

        # -----------------------------
        # Theme (Future)
        # -----------------------------
        "theme": "dark",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_prediction() -> None:
    """
    Clear only prediction-related session data.
    """

    st.session_state.uploaded_image = None
    st.session_state.prediction_result = None
    st.session_state.nutrition_data = None
    st.session_state.top5_predictions = []


def reset_dashboard() -> None:
    """
    Reset dashboard statistics.
    """

    st.session_state.daily_calories = 0
    st.session_state.daily_protein = 0.0
    st.session_state.daily_carbs = 0.0
    st.session_state.daily_fat = 0.0


def add_water(amount: int) -> None:
    """
    Add water intake.

    Parameters
    ----------
    amount : int
        Water amount in milliliters.
    """

    st.session_state.water_intake += amount


def reset_water() -> None:
    """
    Reset daily water intake.
    """

    st.session_state.water_intake = 0


def update_page(page_name: str) -> None:
    """
    Update the currently selected page.

    Parameters
    ----------
    page_name : str
        Name of the selected page.
    """

    st.session_state.current_page = page_name