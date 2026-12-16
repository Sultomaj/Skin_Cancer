
import gc
import json
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from src.dataset import build_dataloaders
from src.models import get_model


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ID = "nodoubttome/skin-cancer9-classesisic"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "split_manifest.csv"

CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "validation_evaluation"

NUM_CLASSES = 9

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

EXPERIMENTS = [
    "E1_ResNet50_Standard_CE",
    "E2_ResNet50_Weighted_CE",
    "E3_ResNet50_Weighted_Sampler",
    "E4_ResNet50_Focal_Loss",
    "E5_ViT_B16_Standard_CE",
]


# ============================================================
# DEVICE
# ============================================================

def get_device():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")
    return device


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, loader, device):
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.tolist())
            all_predictions.extend(
                predictions.cpu().tolist()
            )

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

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES))
    )

    class_metrics = {}

    for index, class_name in enumerate(CLASS_NAMES):
        class_metrics[class_name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1[index]),
            "support": int(support[index])
        }

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "class_metrics": class_metrics,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "labels": all_labels,
        "predictions": all_predictions
    }


# ============================================================
# MAIN
# ============================================================

def main():
    device = get_device()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    print("\nLocating dataset...")

    dataset_root = kagglehub.dataset_download(
        DATASET_ID
    )

    print(f"Dataset location: {dataset_root}")

    print("\nBuilding validation loader...")

    _, val_loader, _ = build_dataloaders(
        manifest_path=str(MANIFEST_PATH),
        dataset_root=dataset_root,
        sampling_strategy="standard"
    )

    all_results = {}

    # --------------------------------------------------------
    # EVALUATE EACH BEST CHECKPOINT
    # --------------------------------------------------------

    for experiment_name in EXPERIMENTS:

        print("\n" + "=" * 65)
        print(f"Evaluating: {experiment_name}")
        print("=" * 65)

        checkpoint_path = (
            CHECKPOINT_DIR /
            f"{experiment_name}_best.pth"
        )

        if not checkpoint_path.exists():
            print(
                f"Checkpoint missing: {checkpoint_path}"
            )
            continue

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )

        model_name = checkpoint["model_name"]

        model = get_model(
            model_name,
            num_classes=NUM_CLASSES,
            pretrained=False
        ).to(device)

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        results = evaluate_model(
            model,
            val_loader,
            device
        )

        # Save confusion matrix.
        matrix_df = pd.DataFrame(
            results["confusion_matrix"],
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        )

        matrix_path = (
            RESULTS_DIR /
            f"{experiment_name}_confusion_matrix.csv"
        )

        matrix_df.to_csv(matrix_path)

        # Save detailed classification report.
        report_path = (
            RESULTS_DIR /
            f"{experiment_name}_classification_report.json"
        )

        with open(report_path, "w") as file:
            json.dump(
                results["classification_report"],
                file,
                indent=4
            )

        all_results[experiment_name] = {
            "model_name": model_name,
            "checkpoint_epoch": checkpoint["epoch"],
            "checkpoint_macro_f1": checkpoint["val_macro_f1"],
            "checkpoint_val_loss": checkpoint["val_loss"],
            "accuracy": results["accuracy"],
            "macro_f1": results["macro_f1"],
            "class_metrics": results["class_metrics"],
            "confusion_matrix": results["confusion_matrix"]
        }

        print(
            f"Accuracy: {results['accuracy']:.4f}"
        )

        print(
            f"Macro F1: {results['macro_f1']:.4f}"
        )

        print("\nPer-class results:")

        for class_name, metrics in results["class_metrics"].items():
            print(
                f"{class_name:30s} "
                f"Precision: {metrics['precision']:.4f} | "
                f"Recall: {metrics['recall']:.4f} | "
                f"F1: {metrics['f1_score']:.4f} | "
                f"Support: {metrics['support']}"
            )

        print(
            f"\nConfusion matrix saved: {matrix_path}"
        )

        del model
        del checkpoint
        gc.collect()

        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # SAVE COMBINED RESULTS
    # --------------------------------------------------------

    results_path = (
        RESULTS_DIR / "all_validation_results.json"
    )

    with open(results_path, "w") as file:
        json.dump(
            all_results,
            file,
            indent=4
        )

    # Summary comparison.
    summary = []

    for experiment_name, result in all_results.items():
        summary.append({
            "experiment": experiment_name,
            "model": result["model_name"],
            "best_epoch": result["checkpoint_epoch"],
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"]
        })

    summary_df = pd.DataFrame(summary)

    summary_df = summary_df.sort_values(
        by="macro_f1",
        ascending=False
    )

    summary_path = (
        RESULTS_DIR / "validation_comparison.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("VALIDATION EVALUATION COMPLETED")
    print("=" * 65)

    print(summary_df.to_string(index=False))

    print(f"\nResults saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
