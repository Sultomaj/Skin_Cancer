
import os
import gc
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader

import kagglehub

from src.dataset import build_dataloaders
from src.models import get_model


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
NUM_CLASSES = 9
NUM_EPOCHS = 15
PATIENCE = 4

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

DATASET_ID = "nodoubttome/skin-cancer9-classesisic"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "split_manifest.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
HISTORY_DIR = OUTPUT_DIR / "histories"

CLASS_NAMES = [
    "actinic keratosis",
    "basal cell carcinoma",
    "dermatofibroma",
    "melanoma",
    "nevus",
    "pigmented benign keratosis",
    "seborrheic keratosis",
    "squamous cell carcinoma",
    "vascular lesion",
]


# ============================================================
# REPRODUCIBILITY AND DEVICE
# ============================================================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"\nUsing device: {device}")
    return device


# ============================================================
# LOSS FUNCTIONS
# ============================================================

class FocalLoss(nn.Module):
    """
    Multiclass Focal Loss.

    FL = - (1 - p_t)^gamma * log(p_t)

    This implementation uses gamma=2 and no alpha weighting.
    """

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = nn.functional.cross_entropy(
            logits,
            targets,
            reduction="none"
        )

        probabilities = torch.exp(-ce_loss)

        focal_loss = (
            (1 - probabilities) ** self.gamma
        ) * ce_loss

        return focal_loss.mean()


def get_class_weights(manifest_path, device):
    """
    Calculate inverse-frequency class weights using
    training samples only.
    """

    manifest = pd.read_csv(manifest_path)

    train_manifest = manifest[
        manifest["split"] == "train"
    ]

    counts = (
        train_manifest["label"]
        .value_counts()
        .reindex(range(NUM_CLASSES), fill_value=0)
        .sort_index()
    )

    if (counts == 0).any():
        raise ValueError(
            "At least one class has no training samples."
        )

    weights = len(train_manifest) / (
        NUM_CLASSES * counts.values
    )

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    print("\nTraining class weights:")
    for class_name, weight in zip(CLASS_NAMES, weights.tolist()):
        print(f"  {class_name}: {weight:.4f}")

    return weights


def get_loss_function(loss_name, device, class_weights=None):
    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss()

    elif loss_name == "weighted_cross_entropy":
        return nn.CrossEntropyLoss(
            weight=class_weights
        )

    elif loss_name == "focal":
        return FocalLoss(gamma=2.0)

    else:
        raise ValueError(
            f"Unknown loss function: {loss_name}"
        )


# ============================================================
# DATA LOADING
# ============================================================

def get_data_loaders(dataset_root, sampling_strategy):
    return build_dataloaders(
        manifest_path=str(MANIFEST_PATH),
        dataset_root=str(dataset_root),
        sampling_strategy=sampling_strategy
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(all_labels, all_predictions):
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES))
    )

    # Diagonal / row sum = class-wise recall.
    class_recall = {}

    for index, class_name in enumerate(CLASS_NAMES):
        actual_count = matrix[index].sum()

        if actual_count > 0:
            recall = matrix[index, index] / actual_count
        else:
            recall = 0.0

        class_recall[class_name] = round(
            float(recall), 4
        )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "class_recall": class_recall
    }


# ============================================================
# TRAINING AND VALIDATION
# ============================================================

def run_epoch(model, loader, criterion, device, optimizer=None):
    """
    Run one training or validation epoch.

    If optimizer is supplied, model parameters are updated.
    Otherwise, the model is evaluated without gradients.
    """

    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size

        predictions = torch.argmax(outputs, dim=1)

        all_labels.extend(labels.detach().cpu().tolist())
        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

    average_loss = total_loss / len(loader.dataset)

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = float(average_loss)

    return metrics


# ============================================================
# SINGLE EXPERIMENT
# ============================================================

def train_experiment(
    experiment_name,
    model_name,
    loss_name,
    sampling_strategy,
    dataset_root,
    device,
    class_weights
):
    print("\n" + "=" * 65)
    print(f"STARTING EXPERIMENT: {experiment_name}")
    print("=" * 65)

    # Create fresh data loaders for each experiment.
    train_loader, val_loader, _ = get_data_loaders(
        dataset_root,
        sampling_strategy
    )

    # Build model.
    model = get_model(
        model_name,
        num_classes=NUM_CLASSES,
        pretrained=True
    ).to(device)

    # Select loss.
    if loss_name == "weighted_cross_entropy":
        criterion = get_loss_function(
            loss_name,
            device,
            class_weights
        )
    else:
        criterion = get_loss_function(
            loss_name,
            device
        )

    # Optimizer.
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Learning-rate scheduler.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=NUM_EPOCHS
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "train_macro_f1": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
        "learning_rate": []
    }

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    checkpoint_path = (
        CHECKPOINT_DIR / f"{experiment_name}_best.pth"
    )

    # --------------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------------

    for epoch in range(NUM_EPOCHS):

        print(
            f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]"
        )

        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step()

        # Record history.
        history["train_loss"].append(train_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["train_macro_f1"].append(train_metrics["macro_f1"])

        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])

        history["learning_rate"].append(current_lr)

        print(
            f"Train | Loss: {train_metrics['loss']:.4f} "
            f"| Accuracy: {train_metrics['accuracy']:.4f} "
            f"| Macro F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val   | Loss: {val_metrics['loss']:.4f} "
            f"| Accuracy: {val_metrics['accuracy']:.4f} "
            f"| Macro F1: {val_metrics['macro_f1']:.4f}"
        )

        # ----------------------------------------------------
        # CHECKPOINT SELECTION
        # Primary criterion: validation macro F1.
        # Tie-breaker: lower validation loss.
        # ----------------------------------------------------

        improved = (
            val_metrics["macro_f1"] > best_val_f1
            or (
                val_metrics["macro_f1"] == best_val_f1
                and val_metrics["loss"] < best_val_loss
            )
        )

        if improved:
            best_val_f1 = val_metrics["macro_f1"]
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch + 1

            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_macro_f1": best_val_f1,
                    "val_loss": best_val_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "class_names": CLASS_NAMES,
                    "experiment_name": experiment_name
                },
                checkpoint_path
            )

            print(
                f"Best checkpoint saved "
                f"(validation macro F1: {best_val_f1:.4f})"
            )

        else:
            epochs_without_improvement += 1

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if epochs_without_improvement >= PATIENCE:
            print(
                f"\nEarly stopping triggered after "
                f"{epoch + 1} epochs."
            )
            break

    # Save history.
    history_path = (
        HISTORY_DIR / f"{experiment_name}_history.json"
    )

    with open(history_path, "w") as file:
        json.dump(history, file, indent=4)

    print("\nExperiment completed.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation macro F1: {best_val_f1:.4f}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {checkpoint_path}")

    # Clean up before the next experiment.
    del model
    del optimizer
    del scheduler
    del criterion
    del train_loader
    del val_loader

    gc.collect()

    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "experiment": experiment_name,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_loss": best_val_loss,
        "checkpoint": str(checkpoint_path),
        "history": str(history_path)
    }


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed()
    device = get_device()

    # Verify required files and folders.
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    # Download or locate dataset.
    print("\nLocating ISIC dataset...")

    dataset_root = kagglehub.dataset_download(DATASET_ID)

    print(f"Dataset location: {dataset_root}")

    # Confirm that manifest paths resolve against this root.
    manifest = pd.read_csv(MANIFEST_PATH)

    first_path = manifest.iloc[0]["filepath"]
    sample_path = Path(dataset_root) / first_path

    if not sample_path.exists():
        raise FileNotFoundError(
            "Dataset path check failed.\n"
            f"Expected image: {sample_path}\n"
            "Check the manifest filepath and dataset root."
        )

    print("Dataset path check passed.")

    # Class weights calculated only from training records.
    class_weights = get_class_weights(
        MANIFEST_PATH,
        device
    )

    # --------------------------------------------------------
    # EXPERIMENT DEFINITIONS
    # --------------------------------------------------------

    experiments = [
        {
            "name": "E1_ResNet50_Standard_CE",
            "model": "resnet50",
            "loss": "cross_entropy",
            "sampling": "standard"
        },
        {
            "name": "E2_ResNet50_Weighted_CE",
            "model": "resnet50",
            "loss": "weighted_cross_entropy",
            "sampling": "standard"
        },
        {
            "name": "E3_ResNet50_Weighted_Sampler",
            "model": "resnet50",
            "loss": "cross_entropy",
            "sampling": "weighted"
        },
        {
            "name": "E4_ResNet50_Focal_Loss",
            "model": "resnet50",
            "loss": "focal",
            "sampling": "standard"
        },
        {
            "name": "E5_ViT_B16_Standard_CE",
            "model": "vit_b_16",
            "loss": "cross_entropy",
            "sampling": "standard"
        }
    ]

    results = []

    # --------------------------------------------------------
    # RUN EXPERIMENTS SEQUENTIALLY
    # --------------------------------------------------------

    for experiment in experiments:

        result = train_experiment(
            experiment_name=experiment["name"],
            model_name=experiment["model"],
            loss_name=experiment["loss"],
            sampling_strategy=experiment["sampling"],
            dataset_root=dataset_root,
            device=device,
            class_weights=class_weights
        )

        results.append(result)

        # Save progress after every completed experiment.
        with open(OUTPUT_DIR / "experiment_results.json", "w") as file:
            json.dump(results, file, indent=4)

    print("\n" + "=" * 65)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 65)

    for result in results:
        print(
            f"{result['experiment']}: "
            f"Best validation macro F1 = "
            f"{result['best_val_macro_f1']:.4f}"
        )

    print(
        f"\nResults saved in: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
