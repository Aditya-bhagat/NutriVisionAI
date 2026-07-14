from pathlib import Path
import json

import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from models.config import (
    DEVICE,
    CHECKPOINT_DIR,
    LOG_DIR,
)

from models.dataset import get_dataloaders
from models.efficientnet import get_model
#==========================================================
# Load Model Checkpoint     
#==========================================================
def load_model():

    checkpoint_path = Path(CHECKPOINT_DIR) / "best_model.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at:\n{checkpoint_path}"
        )
    if checkpoint_path.stat().st_size == 0:
        raise ValueError(
            f"Checkpoint file is empty:\n{checkpoint_path}"
        )

    model = get_model()

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)

    model.eval()

    return model
#==========================================================
# Evaluate Model
#==========================================================
def evaluate():

    print("=" * 60)
    print("NutriVision AI - Evaluation")
    print("=" * 60)

    _, _, test_loader, class_names = get_dataloaders()

    model = load_model()

    all_labels = []

    all_predictions = []

    correct = 0

    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = outputs.max(1)

            correct += (predicted == labels).sum().item()

            total += labels.size(0)

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predicted.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="weighted",
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="weighted",
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted",
    )

    print(f"\nTest Accuracy : {accuracy*100:.2f}%")
    print(f"Precision    : {precision:.4f}")
    print(f"Recall       : {recall:.4f}")
    print(f"F1 Score     : {f1:.4f}")

    return (
        all_labels,
        all_predictions,
        class_names,
        accuracy,
        precision,
        recall,
        f1,
    )
#==========================================================
# Save Evaluation Results
#==========================================================
def save_results(
    accuracy,
    precision,
    recall,
    f1,
):

    results = {

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1_score": f1,

    }

    filepath = Path(LOG_DIR) / "evaluation_results.json"

    with open(filepath, "w") as file:

        json.dump(
            results,
            file,
            indent=4,
        )
#==========================================================
# MAIN
#==========================================================
def main():

    (
        labels,
        predictions,
        class_names,
        accuracy,
        precision,
        recall,
        f1,
    ) = evaluate()

    save_results(
        accuracy,
        precision,
        recall,
        f1,
    )


if __name__ == "__main__":
    main()