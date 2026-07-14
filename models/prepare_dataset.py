import os
import random
import shutil
from pathlib import Path

# -----------------------------
# Configuration
# -----------------------------

DATASET_ROOT = Path("dataset/food-101")
IMAGES_DIR = DATASET_ROOT / "images"
META_DIR = DATASET_ROOT / "meta"

OUTPUT_ROOT = Path("dataset")

TRAIN_OUT = OUTPUT_ROOT / "train"
VALID_OUT = OUTPUT_ROOT / "valid"
TEST_OUT = OUTPUT_ROOT / "test"

VALID_SPLIT = 0.20
RANDOM_SEED = 42

SELECTED_CLASSES = [
    "apple_pie",
    "caesar_salad",
    "cheesecake",
    "chicken_curry",
    "club_sandwich",
    "donuts",
    "fish_and_chips",
    "french_fries",
    "fried_rice",
    "garlic_bread",
    "grilled_cheese_sandwich",
    "hamburger",
    "hot_dog",
    "ice_cream",
    "omelette",
    "pancakes",
    "pizza",
    "ramen",
    "spaghetti_bolognese",
    "steak"
]

random.seed(RANDOM_SEED)


# -----------------------------
# Helper Functions
# -----------------------------

def read_split(file_path):
    with open(file_path, "r") as f:
        return [line.strip() for line in f.readlines()]


def copy_image(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


# -----------------------------
# Load Metadata
# -----------------------------

train_list = read_split(META_DIR / "train.txt")
test_list = read_split(META_DIR / "test.txt")

print(f"Total Train Images : {len(train_list)}")
print(f"Total Test Images  : {len(test_list)}")


# -----------------------------
# Filter Classes
# -----------------------------

selected_train = []

for item in train_list:
    cls = item.split("/")[0]
    if cls in SELECTED_CLASSES:
        selected_train.append(item)

selected_test = []

for item in test_list:
    cls = item.split("/")[0]
    if cls in SELECTED_CLASSES:
        selected_test.append(item)

print(f"Selected Train Images : {len(selected_train)}")
print(f"Selected Test Images  : {len(selected_test)}")


# -----------------------------
# Train / Validation Split
# -----------------------------

classwise = {}

for item in selected_train:
    cls = item.split("/")[0]
    classwise.setdefault(cls, []).append(item)

train_final = []
valid_final = []

for cls, images in classwise.items():
    random.shuffle(images)

    split_idx = int(len(images) * (1 - VALID_SPLIT))

    train_final.extend(images[:split_idx])
    valid_final.extend(images[split_idx:])


# -----------------------------
# Copy Files
# -----------------------------

def process(items, destination):

    for item in items:

        cls, image_name = item.split("/")

        src = IMAGES_DIR / cls / f"{image_name}.jpg"
        dst = destination / cls / f"{image_name}.jpg"

        copy_image(src, dst)


print("\nCreating Train Dataset...")
process(train_final, TRAIN_OUT)

print("Creating Validation Dataset...")
process(valid_final, VALID_OUT)

print("Creating Test Dataset...")
process(selected_test, TEST_OUT)

print("\nDataset Prepared Successfully!")

print(f"\nTrain Images : {len(train_final)}")
print(f"Validation   : {len(valid_final)}")
print(f"Test         : {len(selected_test)}")