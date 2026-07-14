from pathlib import Path
import argparse
from unittest import result

from models.utils import (
    load_trained_model,
    preprocess_image,
    load_class_names,
    predict_topk,
)

from models.config import (
    HIGH_CONFIDENCE_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
)
from nutrition.nutrition import get_nutrition

# ==========================================================
# Predict Image
# ==========================================================
def predict_image(image_path):
    """
    Predict a single image.

    Returns:
        Dictionary containing prediction results.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    model = load_trained_model()

    class_names = load_class_names()

    image = preprocess_image(image_path)

    predictions = predict_topk(
        model=model,
        image_tensor=image,
        class_names=class_names,
        k=5,
    )

    confidence = predictions[0]["confidence"]

    if confidence >= HIGH_CONFIDENCE_THRESHOLD:
        status = "High Confidence"

    elif confidence >= LOW_CONFIDENCE_THRESHOLD:
        status = "Closest Match"

    else:
        status = "Unknown Food"

    nutrition = get_nutrition(
        predictions[0]["class"]
    )

    result = {
        "prediction": predictions[0]["class"],
        "confidence": confidence,
        "status": status,
        "nutrition": nutrition,
        "top5": predictions,
    }

    return result


# ==========================================================
# Print Results
# ==========================================================
def print_prediction(result):

    print("\n" + "=" * 60)
    print("NutriVision AI Prediction")
    print("=" * 60)

    print(f"\nPrediction Status : {result['status']}")

    if result["status"] == "High Confidence":

        print(f"Predicted Food    : {result['prediction']}")
        print(f"Confidence        : {result['confidence']:.2f}%")

    elif result["status"] == "Closest Match":

        print("\n⚠ This food may not belong to the trained classes.")
        print(f"Closest Match     : {result['prediction']}")
        print(f"Confidence        : {result['confidence']:.2f}%")

    else:

        print("\n❌ Unknown food detected.")
        print("This image is outside the current 20 supported food classes.")
        print(f"Closest Match     : {result['prediction']}")
        print(f"Confidence        : {result['confidence']:.2f}%")

    

    print("\nNutrition Information")
    print("-" * 60)

    nutrition = result["nutrition"]

    if nutrition is not None:

        print(f"Serving   : {nutrition['serving']}")
        print(f"Calories  : {nutrition['calories']} kcal")
        print(f"Protein   : {nutrition['protein']} g")
        print(f"Carbs     : {nutrition['carbs']} g")
        print(f"Fat       : {nutrition['fat']} g")

    else:

        print("Nutrition information not available.")

    print("\nTop 5 Predictions")
    print("-" * 60)    

    for i, prediction in enumerate(result["top5"], start=1):

        print(
            f"{i}. "
            f"{prediction['class']:<30}"
            f"{prediction['confidence']:.2f}%"
        )


# ==========================================================
# Main
# ==========================================================
def main():

    parser = argparse.ArgumentParser(
        description="NutriVision AI Prediction"
    )

    parser.add_argument(
        "image",
        help="Path to input image",
    )

    args = parser.parse_args()

    result = predict_image(args.image)

    print_prediction(result)


if __name__ == "__main__":
    main()