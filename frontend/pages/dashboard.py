"""
frontend/pages/dashboard.py

Main Dashboard Page

Author : Aditya Bhagat
Project : NutriVision AI
"""

from __future__ import annotations

from pathlib import Path
from unittest import result

import streamlit as st
from PIL import Image

from models.predict import predict_image


# ==========================================================
# CONSTANTS
# ==========================================================

SUPPORTED_TYPES = ["jpg", "jpeg", "png"]


# ==========================================================
# HEADER
# ==========================================================
def dashboard_header() -> None:
    """
    Display dashboard header.
    """

    left, right = st.columns([8, 1])

    with left:

        st.title("🍽️ NutriVision AI")

        st.caption(
            "Smart Food Recognition & Nutrition Analysis"
        )

    with right:

        st.success("🤖 AI Powered")

    st.divider()

# ==========================================================
# UPLOAD SECTION
# ==========================================================

def upload_section() -> Path | None:
    """
    Upload image and save it temporarily.

    Returns
    -------
    Path | None
    """

   

    uploaded_file = st.file_uploader(

        "Choose an image",

        type=SUPPORTED_TYPES,

        help="Supported formats: JPG, JPEG, PNG"

    )

    if uploaded_file is None:
        return None

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        use_container_width=True
    )

    temp_dir = Path("temp")

    temp_dir.mkdir(exist_ok=True)

    temp_path = temp_dir / uploaded_file.name

    image.save(temp_path)

    return temp_path


# ==========================================================
# ANALYZE BUTTON
# ==========================================================

def analyze_image(image_path: Path):
    """
    Run AI prediction.
    """

    if st.button(
        "🔍 Analyze Food",
        type="primary",
        use_container_width=True,
    ):

        with st.spinner("Analyzing image..."):

            try:

                result = predict_image(image_path)

                st.session_state.prediction_result = result

            except Exception as e:

                st.error(e)


# ==========================================================
# MAIN PAGE
# ==========================================================

def show_dashboard():
    """
    Main Dashboard Page.
    """

    dashboard_header()

    left, right = st.columns(
        [1.1, 1],
        gap="large"
    )

    # ======================================================
    # LEFT PANEL
    # ======================================================

    with left:

        with st.container(border=True):

            st.subheader("📤 Upload Food Image")

            image_path = upload_section()

            if image_path is not None:

                st.divider()

                analyze_image(image_path)

    # ======================================================
    # RIGHT PANEL
    # ======================================================

    with right:

        with st.container(border=True):

            st.subheader("🤖 AI Prediction")

            if st.session_state.get("prediction_result"):

                prediction_section(
                    st.session_state.prediction_result
                )

            else:

                st.markdown(
                    """
                    ### 🍽️ Ready to Analyze

                    Upload a food image from the left panel.

                    Click **Analyze Food**.

                    AI will identify the food and estimate
                    its nutrition.
                    """
                )

    # ======================================================
    # RESULTS
    # ======================================================

    if st.session_state.get("prediction_result"):

        result = st.session_state.prediction_result

        st.divider()

        with st.container(border=True):

            nutrition_section(result)

        st.divider()

        with st.container(border=True):

            top5_section(result)

# ==========================================================
# PREDICTION SECTION
# ==========================================================

def prediction_section(result: dict):

    prediction = result["prediction"].replace("_", " ").title()

    confidence = result["confidence"]

    status = result["status"]

    st.metric(
        "Prediction",
        prediction,
    )

    st.metric(
        "Confidence",
        f"{confidence:.2f}%"
    )

    if status == "High Confidence":

        st.success(status)

    elif status == "Closest Match":

        st.warning(status)

    else:

        st.error(status)

    st.progress(confidence / 100)


# ==========================================================
# TOP 5 PREDICTIONS
# ==========================================================

def top5_section(result: dict) -> None:
    """
    Display Top-5 predictions.
    """

    predictions = result.get("top5", [])

    if not predictions:
        return

    st.markdown("### 🏆 Top 5 Predictions")

    for i, item in enumerate(predictions, start=1):

        food = item["class"].replace("_", " ").title()

        confidence = item["confidence"]

        st.write(f"**{i}. {food}**")

        st.progress(confidence / 100)

        st.caption(f"{confidence:.2f}%")
# ==========================================================
# NUTRITION SECTION
# ==========================================================

def nutrition_section(result: dict) -> None:
    """
    Display nutrition information.
    """

    nutrition = result.get("nutrition")

    if nutrition is None:
        st.warning("Nutrition information unavailable.")
        return

    st.markdown("---")
    st.subheader("🥗 Nutrition Facts")

    calories = nutrition.get("calories", 0)
    protein = nutrition.get("protein", 0)
    carbs = nutrition.get("carbs", 0)
    fat = nutrition.get("fat", 0)

    # ------------------------------------------------------
    # Nutrition Metrics
    # ------------------------------------------------------
    c1, c2 = st.columns(2)

    c3, c4 = st.columns(2)

    with c1:
        st.metric("🔥 Calories", f"{calories} kcal")

    with c2:
        st.metric("💪 Protein", f"{protein} g")

    with c3:
        st.metric("🍚 Carbs", f"{carbs} g")

    with c4:
        st.metric("🧈 Fat", f"{fat} g")
  
    # ------------------------------------------------------
    # Serving Information
    # ------------------------------------------------------

    st.markdown("### 📋 Serving Information")

    left, right = st.columns(2)

    with left:

        st.write("**Food**")

        st.success(
            nutrition["food"]
            .replace("_", " ")
            .title()
        )

    with right:

        st.write("**Serving Size**")

        st.info(
            nutrition["serving"]
        )

    # ------------------------------------------------------
    # Macronutrient Breakdown
    # ------------------------------------------------------

    st.markdown("### 📊 Macronutrient Breakdown")

    total = protein + carbs + fat

    if total == 0:
        return

    st.write("Protein")

    st.progress(protein / total)

    st.write("Carbohydrates")

    st.progress(carbs / total)

    st.write("Fat")

    st.progress(fat / total)
