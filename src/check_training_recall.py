
from pathlib import Path

import kagglehub
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from src.dataset import get_transforms
from src.models import get_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = PROJECT_ROOT / "data" / "split_manifest.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "error_inspection"

DATASET_ID = "nodoubttome/skin-cancer9-classesisic"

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

TARGET_CLASS = "seborrheic keratosis"
TARGET_LABEL = CLASS_NAMES.index(TARGET_CLASS)

BATCH_SIZE = 16


class ImageDataset(Dataset):

    def __init__(self, dataframe, dataset_root):
        self.data = dataframe.reset_index(drop=True)
        self.dataset_root = Path(dataset_root)

        # Use deterministic evaluation transforms.
        self.transform = get_transforms("validation")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image_path = self.dataset_root / row["filepath"]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        return image, int(row["label"]), row["filepath"]


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(experiment_name, model_name, device):

    checkpoint_path = (
        CHECKPOINT_DIR / f"{experiment_name}_best.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model = get_model(
        model_name,
        num_classes=9,
        pretrained=False
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def evaluate_class(model, loader, device):

    results = []

    with torch.no_grad():

        for images, labels, paths in loader:

            images = images.to(device)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            predictions = outputs.argmax(dim=1).cpu().tolist()
            confidences = probabilities.max(dim=1).values.cpu().tolist()

            labels = labels.tolist()

            for path, true_label, prediction, confidence in zip(
                paths, labels, predictions, confidences
            ):
                results.append({
                    "filepath": path,
                    "true_class": CLASS_NAMES[true_label],
                    "predicted_class": CLASS_NAMES[prediction],
                    "confidence": round(confidence, 4),
                    "correct": prediction == true_label
                })

    return results


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    dataset_root = kagglehub.dataset_download(DATASET_ID)

    manifest = pd.read_csv(MANIFEST_PATH)

    # Select only seborrheic keratosis training images.
    train_data = manifest[
        (manifest["split"] == "train")
        & (manifest["label"] == TARGET_LABEL)
    ].copy()

    print(f"\nTraining images: {len(train_data)}")

    dataset = ImageDataset(train_data, dataset_root)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    experiments = [
        ("E1_ResNet50_Standard_CE", "resnet50"),
        ("E5_ViT_B16_Standard_CE", "vit_b_16")
    ]

    comparison = {}

    for experiment_name, model_name in experiments:

        print("\n" + "=" * 60)
        print(f"Evaluating {experiment_name}")
        print("=" * 60)

        model = load_model(
            experiment_name,
            model_name,
            device
        )

        results = evaluate_class(model, loader, device)

        correct = sum(item["correct"] for item in results)
        total = len(results)

        recall = correct / total if total else 0

        predicted_counts = pd.Series(
            [item["predicted_class"] for item in results]
        ).value_counts()

        print(f"\nCorrect: {correct}/{total}")
        print(f"Training recall: {recall:.4f}")

        print("\nPredicted class distribution:")

        for class_name, count in predicted_counts.items():
            print(f"{class_name}: {count}")

        comparison[experiment_name] = {
            "correct": correct,
            "total": total,
            "recall": recall,
            "predicted_counts": predicted_counts.to_dict()
        }

        results_path = (
            OUTPUT_DIR /
            f"{experiment_name}_training_predictions.csv"
        )

        pd.DataFrame(results).to_csv(
            results_path,
            index=False
        )

        print(f"\nSaved: {results_path}")

        del model

        if device.type == "mps":
            torch.mps.empty_cache()

    print("\n" + "=" * 60)
    print("TRAINING CLASS RECALL COMPARISON")
    print("=" * 60)

    for name, result in comparison.items():
        print(
            f"{name}: "
            f"{result['correct']}/{result['total']} "
            f"({result['recall']:.2%})"
        )


if __name__ == "__main__":
    main()
