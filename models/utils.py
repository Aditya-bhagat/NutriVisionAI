from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from models.config import (
    DEVICE,
    CHECKPOINT_DIR,
    IMAGE_SIZE,
)

from models.efficientnet import get_model
from models.config import (
    DEVICE,
    CHECKPOINT_DIR,
    IMAGE_SIZE,
    TRAIN_DIR,
)


# ==========================================================
# Image Transform
# ==========================================================

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ==========================================================
# Load Trained Model
# ==========================================================

def load_trained_model():

    checkpoint_path = Path(CHECKPOINT_DIR) / "best_model.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}"
        )

    if checkpoint_path.stat().st_size == 0:
        raise ValueError(
            "Checkpoint file is empty."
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


# ==========================================================
# Preprocess Image
# ==========================================================

def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image_transform(image)

    image = image.unsqueeze(0)

    image = image.to(DEVICE)

    return image


# ==========================================================
# Load Class Names
# ==========================================================

def load_class_names():

    dataset_dir = TRAIN_DIR

    classes = sorted(
        [
            folder.name
            for folder in dataset_dir.iterdir()
            if folder.is_dir()
        ]
    )

    return classes


# ==========================================================
# Top-K Prediction
# ==========================================================

def predict_topk(
    model,
    image_tensor,
    class_names,
    k=5,
):

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1,
        )

        scores, indices = torch.topk(
            probabilities,
            k=k,
        )

    predictions = []

    for score, index in zip(
        scores[0],
        indices[0],
    ):

        predictions.append(

            {
                "class": class_names[index.item()],
                "confidence": score.item() * 100,
            }

        )

    return predictions