import json
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from models.config import (
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    MIN_DELTA,
    WEIGHT_DECAY,
    CHECKPOINT_DIR,
    LOG_DIR,
    EARLY_STOPPING_PATIENCE,
    MIN_DELTA
)

from models.dataset import get_dataloaders
from models.efficientnet import get_model


# ==========================================================
# Train One Epoch
# ==========================================================
def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    scaler,
    device,
):
    """
    Train the model for one epoch.

    Returns:
        epoch_loss
        epoch_accuracy
    """

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        dataloader,
        desc="Training",
        leave=False,
    )

    for images, labels in progress_bar:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        device_type = device.type if isinstance(device, torch.device) else device

        with torch.amp.autocast(
            device_type=device_type,
            enabled=(device_type == "cuda"),
        ):

            outputs = model(images)

            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += labels.size(0)

        correct += predicted.eq(labels).sum().item()

        avg_loss = running_loss / (progress_bar.n + 1)

        accuracy = 100.0 * correct / total

        progress_bar.set_postfix(
            loss=f"{avg_loss:.4f}",
            acc=f"{accuracy:.2f}%"
        )

    epoch_loss = running_loss / len(dataloader)

    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy

# ==========================================================
# Validate One Epoch
# ==========================================================
def validate_one_epoch(
    model,
    dataloader,
    criterion,
    device,
):
    """
    Validate the model for one epoch.

    Returns:
        epoch_loss
        epoch_accuracy
    """

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        progress_bar = tqdm(
            dataloader,
            desc="Validation",
            leave=False,
        )

        for images, labels in progress_bar:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            device_type = device.type

            with torch.amp.autocast(
                device_type=device_type,
                enabled=(device_type == "cuda"),
            ):

                outputs = model(images)

                loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = outputs.max(1)

            total += labels.size(0)

            correct += predicted.eq(labels).sum().item()

            avg_loss = running_loss / (progress_bar.n + 1)

            accuracy = 100.0 * correct / total

            progress_bar.set_postfix(
                loss=f"{avg_loss:.4f}",
                acc=f"{accuracy:.2f}%"
            )

    epoch_loss = running_loss / len(dataloader)

    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy

# ==========================================================
# Save Model Checkpoint
# ==========================================================
def save_checkpoint(
    model,
    optimizer,
    epoch,
    val_accuracy,
    filepath,
):
    """
    Save training checkpoint.
    """

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "validation_accuracy": val_accuracy,
    }

    torch.save(checkpoint, filepath)

# ==========================================================
# Save Training History
# ==========================================================
def save_training_history(
    history,
    filepath,
):
    """
    Save training history as JSON.
    """

    with open(filepath, "w") as file:
        json.dump(history, file, indent=4)

# ==========================================================
# Plot Training History
# ==========================================================
def plot_training_history(history, save_dir):
    """
    Plot and save training curves.
    """

    save_dir = Path(save_dir)

    epochs = range(1, len(history["train_loss"]) + 1)

    # -------------------------
    # Loss Curve
    # -------------------------
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_loss"],
        label="Train Loss",
        linewidth=2,
    )

    plt.plot(
        epochs,
        history["validation_loss"],
        label="Validation Loss",
        linewidth=2,
    )

    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(save_dir / "loss_curve.png")

    plt.close()

    # -------------------------
    # Accuracy Curve
    # -------------------------
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_accuracy"],
        label="Train Accuracy",
        linewidth=2,
    )

    plt.plot(
        epochs,
        history["validation_accuracy"],
        label="Validation Accuracy",
        linewidth=2,
    )

    plt.title("Training vs Validation Accuracy")

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy (%)")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(save_dir / "accuracy_curve.png")

    plt.close()



# ==========================================================
# Main
# ==========================================================
def main():

    print("=" * 60)
    print("          NutriVision AI - Model Training")
    print("=" * 60)

    checkpoint_dir = Path(CHECKPOINT_DIR)
    log_dir = Path(LOG_DIR)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nUsing Device: {DEVICE}")

    print("\nLoading Dataset...")

    train_loader, valid_loader, test_loader, class_names = get_dataloaders()

    print(f"Training Batches   : {len(train_loader)}")
    print(f"Validation Batches : {len(valid_loader)}")
    print(f"Testing Batches    : {len(test_loader)}")
    print(f"Number of Classes  : {len(class_names)}")

    print("\nLoading Model...")

    model = get_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    if isinstance(DEVICE, torch.device):
        amp_enabled = DEVICE.type == "cuda"
        device_type = DEVICE.type
    else:
        amp_enabled = DEVICE == "cuda"
        device_type = DEVICE

    scaler = torch.amp.GradScaler(
        device_type,
        enabled=amp_enabled,
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
    }

    best_validation_accuracy = 0.0
    early_stop_counter = 0

    print("\nInitialization Complete.")
    print("\nStarting Training...\n")

    best_validation_accuracy = 0.0
    early_stop_counter = 0

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
    }

    for epoch in range(EPOCHS):

        print("=" * 60)
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print("=" * 60)

        # -----------------------------
        # Train
        # -----------------------------
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            DEVICE,
        )

        # -----------------------------
        # Validation
        # -----------------------------
        validation_loss, validation_accuracy = validate_one_epoch(
            model,
            valid_loader,
            criterion,
            DEVICE,
        )

        # -----------------------------
        # Update Scheduler
        # -----------------------------
        scheduler.step(validation_loss)

        # -----------------------------
        # Save History
        # -----------------------------
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_loss"].append(validation_loss)
        history["validation_accuracy"].append(validation_accuracy)

        # -----------------------------
        # Save Last Model
        # -----------------------------
        save_checkpoint(
            model,
            optimizer,
            epoch + 1,
            validation_accuracy,
            checkpoint_dir / "last_model.pth",
        )

        # -----------------------------
        # Best Model + Early Stopping
        # -----------------------------
        if validation_accuracy > best_validation_accuracy + MIN_DELTA:

            best_validation_accuracy = validation_accuracy
            early_stop_counter = 0

            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                validation_accuracy,
                checkpoint_dir / "best_model.pth",
            )

            print("\nBest model updated!")
        else:
            early_stop_counter += 1
            print(f"\nNo improvement in validation accuracy. Early stop counter: {early_stop_counter}/{EARLY_STOPPING_PATIENCE}")
    

        # -----------------------------
        # Save Training History
        # -----------------------------
        save_training_history(
            history,
            log_dir / "training_history.json",
        )

        # -----------------------------
        # Print Results
        # -----------------------------
        print(f"Train Loss        : {train_loss:.4f}")
        print(f"Train Accuracy    : {train_accuracy:.2f}%")
        print(f"Validation Loss   : {validation_loss:.4f}")
        print(f"Validation Accuracy : {validation_accuracy:.2f}%")
        print(f"Best Accuracy     : {best_validation_accuracy:.2f}%")
        # -----------------------------
        # Early Stopping
        # -----------------------------
        if early_stop_counter >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping triggered. Stopping training.")
            break   

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    plot_training_history(
        history,
        log_dir,
)

    print(f"\nBest Validation Accuracy: {best_validation_accuracy:.2f}%")
    print(f"Best Model Saved To: {checkpoint_dir / 'best_model.pth'}")
    print(f"Training History Saved To: {log_dir / 'training_history.json'}")


if __name__ == "__main__":
    main()