from pathlib import Path
import torch

# ==========================================================
# Project Paths
# ==========================================================

# models/
BASE_DIR = Path(__file__).resolve().parent

# NutriVisionAI/
PROJECT_ROOT = BASE_DIR.parent

# dataset/
DATA_DIR = PROJECT_ROOT / "dataset"

TRAIN_DIR = DATA_DIR / "train"
VALID_DIR = DATA_DIR / "valid"
TEST_DIR = DATA_DIR / "test"

# models/checkpoints/
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

# models/logs/
LOG_DIR = BASE_DIR / "logs"

# ==========================================================
# Dataset
# ==========================================================

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4

NUM_CLASSES = 20

# ==========================================================
# Training
# ==========================================================

EPOCHS = 30

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# ==========================================================
# Early Stopping
# ==========================================================

EARLY_STOPPING_PATIENCE = 5
MIN_DELTA = 0.001

# ==========================================================
# Model
# ==========================================================

MODEL_NAME = "efficientnet_v2_s"

# ==========================================================
# Device
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ==========================================================
# Prediction Thresholds
# ==========================================================

HIGH_CONFIDENCE_THRESHOLD = 80.0
LOW_CONFIDENCE_THRESHOLD = 50.0