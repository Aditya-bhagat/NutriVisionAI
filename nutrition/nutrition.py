from pathlib import Path

import pandas as pd

# ==========================================================
# Load Nutrition Database
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

CSV_FILE = BASE_DIR / "nutrition.csv"

nutrition_df = pd.read_csv(CSV_FILE)


# ==========================================================
# Nutrition Lookup
# ==========================================================

def get_nutrition(food_name):
    """
    Returns nutrition information for a food.

    Parameters
    ----------
    food_name : str

    Returns
    -------
    dict
    """

    result = nutrition_df[
        nutrition_df["food"] == food_name
    ]

    if result.empty:

        return None

    row = result.iloc[0]

    return {
    "food": str(row["food"]),
    "calories": int(row["calories"]),
    "protein": float(row["protein"]),
    "carbs": float(row["carbs"]),
    "fat": float(row["fat"]),
    "serving": str(row["serving"]),
}