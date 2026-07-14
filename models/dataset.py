from pathlib import Path

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from models.config import (
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
)

# Dataset paths
from models.config import (
    TRAIN_DIR,
    VALID_DIR,
    TEST_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
)


def get_dataloaders():
    """
    Creates DataLoaders for training, validation and testing.

    Returns:
        train_loader
        valid_loader
        test_loader
        class_names
    """

    # -----------------------------
    # Training transforms
    # -----------------------------
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # -----------------------------
    # Validation / Test transforms
    # -----------------------------
    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # -----------------------------
    # Datasets
    # -----------------------------
    train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform,
    )

    valid_dataset = datasets.ImageFolder(
        VALID_DIR,
        transform=test_transform,
    )

    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=test_transform,
    )

    # -----------------------------
    # DataLoaders
    # -----------------------------
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    class_names = train_dataset.classes

    return (
        train_loader,
        valid_loader,
        test_loader,
        class_names,
    )