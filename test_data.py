
import os
import torch
import kagglehub
import pandas as pd

from src.dataset import build_dataloaders

# ============================================================
# 1. LOCATE DATASET
# ============================================================

dataset_path = kagglehub.dataset_download(
    "nodoubttome/skin-cancer9-classesisic"
)

dataset_root = dataset_path

manifest_path = "data/split_manifest.csv"

# ============================================================
# 2. VERIFY MANIFEST
# ============================================================

print("\nChecking manifest...")

assert os.path.exists(manifest_path), (
    "Manifest not found. Run prepare_data.py first."
)

manifest = pd.read_csv(manifest_path)

print("Manifest loaded successfully.")
print("Total records:", len(manifest))

# ============================================================
# 3. BUILD DATALOADERS
# ============================================================

print("\nBuilding dataloaders...")

train_loader, val_loader, test_loader = build_dataloaders(
    manifest_path=manifest_path,
    dataset_root=dataset_root,
    sampling_strategy="standard"
)

# ============================================================
# 4. CHECK BATCH SHAPES
# ============================================================

print("\nTesting training batch...")

images, labels = next(iter(train_loader))

print("Training images shape:", images.shape)
print("Training labels shape:", labels.shape)

print("\nTesting validation batch...")

val_images, val_labels = next(iter(val_loader))

print("Validation images shape:", val_images.shape)
print("Validation labels shape:", val_labels.shape)

print("\nTesting test batch...")

test_images, test_labels = next(iter(test_loader))

print("Test images shape:", test_images.shape)
print("Test labels shape:", test_labels.shape)

# ============================================================
# 5. VERIFY DATA
# ============================================================

assert images.ndim == 4
assert images.shape[1:] == (3, 224, 224)

assert labels.min().item() >= 0
assert labels.max().item() < 9

assert len(train_loader.dataset) == 1903
assert len(val_loader.dataset) == 336
assert len(test_loader.dataset) == 118

assert torch.isfinite(images).all()

print("\nAll dataset checks passed!")

print("No training performed.")
