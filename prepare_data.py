
import os
import kagglehub
import pandas as pd
import numpy as np

from torchvision.datasets import ImageFolder
from sklearn.model_selection import train_test_split
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ID = "nodoubttome/skin-cancer9-classesisic"

RANDOM_SEED = 42
VALIDATION_SIZE = 0.15

OUTPUT_DIR = "data"
MANIFEST_PATH = os.path.join(
    OUTPUT_DIR, "split_manifest.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# DOWNLOAD / LOCATE DATASET
# ============================================================

print("Locating ISIC dataset...")

dataset_path = kagglehub.dataset_download(DATASET_ID)

dataset_root = os.path.join(
    dataset_path,
    "Skin cancer ISIC The International Skin Imaging Collaboration"
)

train_path = os.path.join(dataset_root, "Train")
test_path = os.path.join(dataset_root, "Test")

if not os.path.isdir(train_path):
    raise FileNotFoundError(f"Training directory not found: {train_path}")

if not os.path.isdir(test_path):
    raise FileNotFoundError(f"Test directory not found: {test_path}")

# ============================================================
# LOAD DATASETS
# ============================================================

train_dataset = ImageFolder(train_path)
test_dataset = ImageFolder(test_path)

class_names = train_dataset.classes
class_to_idx = train_dataset.class_to_idx

if test_dataset.class_to_idx != class_to_idx:
    raise ValueError(
        "Training and test class mappings do not match."
    )

print("\nClass mapping:")
print(class_to_idx)

print(f"\nTraining images: {len(train_dataset)}")
print(f"Test images: {len(test_dataset)}")
print(f"Number of classes: {len(class_names)}")

if len(class_names) != 9:
    raise ValueError(
        f"Expected 9 classes, found {len(class_names)}"
    )

# ============================================================
# STRATIFIED TRAIN / VALIDATION SPLIT
# ============================================================

labels = np.array(train_dataset.targets)
indices = np.arange(len(train_dataset))

train_indices, val_indices = train_test_split(
    indices,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_SEED,
    stratify=labels
)

# ============================================================
# BUILD MANIFEST
# ============================================================

records = []

def add_records(dataset, selected_indices, split_name):
    for idx in selected_indices:
        image_path, label = dataset.samples[int(idx)]

        relative_path = os.path.relpath(
            image_path, dataset_path
        )

        records.append({
            "filepath": relative_path,
            "label": int(label),
            "class_name": dataset.classes[label],
            "split": split_name
        })

add_records(train_dataset, train_indices, "train")

add_records(train_dataset, val_indices, "validation")

add_records(
    test_dataset,
    np.arange(len(test_dataset)),
    "test"
)

manifest = pd.DataFrame(records)

manifest.to_csv(MANIFEST_PATH, index=False)

# ============================================================
# REPORT DISTRIBUTIONS
# ============================================================

print("\nPartition sizes:")
print(manifest["split"].value_counts())

print("\nClass distribution by partition:")

distribution = pd.crosstab(
    manifest["class_name"],
    manifest["split"]
)

print(distribution)

print("\nManifest saved to:", MANIFEST_PATH)

print("\nDataset preparation completed.")
