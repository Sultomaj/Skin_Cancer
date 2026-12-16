
import os
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# TRANSFORMS
# ============================================================

def get_transforms(split):

    if split == "train":
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD
            )
        ])

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])


# ============================================================
# CUSTOM DATASET
# ============================================================

class ISICDataset(Dataset):

    def __init__(self, manifest, dataset_root, split):

        self.data = manifest[
            manifest["split"] == split
        ].reset_index(drop=True)

        self.dataset_root = dataset_root
        self.transform = get_transforms(split)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = os.path.join(
            self.dataset_root,
            row["filepath"]
        )

        image = Image.open(image_path).convert("RGB")

        label = int(row["label"])

        if self.transform:
            image = self.transform(image)

        return image, label


# ============================================================
# SAMPLER
# ============================================================

def create_weighted_sampler(dataset):

    labels = dataset.data["label"].values

    class_counts = dataset.data["label"].value_counts().sort_index()

    class_weights = {
        class_id: 1.0 / count
        for class_id, count in class_counts.items()
    }

    sample_weights = [
        class_weights[label]
        for label in labels
    ]

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )


# ============================================================
# DATALOADER BUILDER
# ============================================================

def build_dataloaders(
    manifest_path,
    dataset_root,
    sampling_strategy="standard"
):

    manifest = pd.read_csv(manifest_path)

    train_dataset = ISICDataset(
        manifest, dataset_root, "train"
    )

    val_dataset = ISICDataset(
        manifest, dataset_root, "validation"
    )

    test_dataset = ISICDataset(
        manifest, dataset_root, "test"
    )

    if sampling_strategy == "weighted":
        sampler = create_weighted_sampler(train_dataset)
        shuffle = False
    else:
        sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    return train_loader, val_loader, test_loader
