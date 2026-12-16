
import os
from pathlib import Path

import kagglehub
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image

from src.dataset import get_transforms
from src.models import get_model


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ID = "nodoubttome/skin-cancer9-classesisic"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = PROJECT_ROOT / "data" / "split_manifest.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "error_inspection"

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

BATCH_SIZE = 4


# ============================================================
# DEVICE
# ============================================================

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(experiment_name, model_name, device):

    checkpoint_path = (
        CHECKPOINT_DIR / f"{experiment_name}_best.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        f"Loaded {experiment_name}, "
        f"best epoch: {checkpoint['epoch']}"
    )

    return model


# ============================================================
# PREDICTION
# ============================================================

def predict_image(model, image, device):

    transform = get_transforms("validation")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    predicted_label = outputs.argmax(dim=1).item()
    confidence = probabilities[0, predicted_label].item()

    return predicted_label, confidence


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"\nUsing device: {device}")

    print("\nLocating dataset...")
    dataset_path = kagglehub.dataset_download(DATASET_ID)

    # Manifest paths are relative to dataset_path.
    dataset_root = Path(dataset_path)

    print("\nLoading manifest...")
    manifest = pd.read_csv(MANIFEST_PATH)

    # Select the 12 seborrheic keratosis validation images.
    target_images = manifest[
        (manifest["split"] == "validation")
        & (manifest["label"] == TARGET_LABEL)
    ].copy()

    print(
        f"\nFound {len(target_images)} "
        f"{TARGET_CLASS} validation images."
    )

    if len(target_images) == 0:
        raise ValueError(
            "No matching validation images found."
        )

    # Load both best models.
    resnet = load_model(
        "E1_ResNet50_Standard_CE",
        "resnet50",
        device
    )

    vit = load_model(
        "E5_ViT_B16_Standard_CE",
        "vit_b_16",
        device
    )

    results = []

    transform = get_transforms("validation")

    # --------------------------------------------------------
    # PREDICT EACH IMAGE
    # --------------------------------------------------------

    for _, row in target_images.iterrows():

        image_path = dataset_root / row["filepath"]

        if not image_path.exists():
            print(f"Missing image: {image_path}")
            continue

        image = Image.open(image_path).convert("RGB")

        image_tensor = (
            transform(image)
            .unsqueeze(0)
            .to(device)
        )

        with torch.no_grad():
            resnet_output = resnet(image_tensor)
            vit_output = vit(image_tensor)

            resnet_probs = torch.softmax(
                resnet_output, dim=1
            )

            vit_probs = torch.softmax(
                vit_output, dim=1
            )

        resnet_pred = resnet_output.argmax(dim=1).item()
        vit_pred = vit_output.argmax(dim=1).item()

        resnet_conf = resnet_probs[0, resnet_pred].item()
        vit_conf = vit_probs[0, vit_pred].item()

        results.append({
            "filename": os.path.basename(row["filepath"]),
            "filepath": row["filepath"],
            "true_label": TARGET_CLASS,
            "resnet_prediction": CLASS_NAMES[resnet_pred],
            "resnet_confidence": round(resnet_conf, 4),
            "resnet_correct": resnet_pred == TARGET_LABEL,
            "vit_prediction": CLASS_NAMES[vit_pred],
            "vit_confidence": round(vit_conf, 4),
            "vit_correct": vit_pred == TARGET_LABEL
        })

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    csv_path = OUTPUT_DIR / "seborrheic_predictions.csv"

    results_df.to_csv(csv_path, index=False)

    print("\nPrediction results:")
    print(
        results_df[
            [
                "filename",
                "resnet_prediction",
                "resnet_confidence",
                "vit_prediction",
                "vit_confidence"
            ]
        ].to_string(index=False)
    )

    print(f"\nCSV saved to: {csv_path}")

    # --------------------------------------------------------
    # DISPLAY IMAGES
    # --------------------------------------------------------

    if not results:
        raise ValueError("No images were successfully evaluated.")

    for start in range(0, len(results), BATCH_SIZE):

        batch = results[start:start + BATCH_SIZE]

        fig, axes = plt.subplots(
            len(batch), 1,
            figsize=(12, 4 * len(batch))
        )

        if len(batch) == 1:
            axes = [axes]

        for ax, result in zip(axes, batch):

            image_path = dataset_root / result["filepath"]
            image = Image.open(image_path).convert("RGB")

            ax.imshow(image)
            ax.axis("off")

            resnet_status = (
                "CORRECT" if result["resnet_correct"]
                else "INCORRECT"
            )

            vit_status = (
                "CORRECT" if result["vit_correct"]
                else "INCORRECT"
            )

            title = (
                f"{result['filename']}\n"
                f"True: {result['true_label']}\n"
                f"ResNet50: {result['resnet_prediction']} "
                f"({result['resnet_confidence']:.1%}) - "
                f"{resnet_status}\n"
                f"ViT-B/16: {result['vit_prediction']} "
                f"({result['vit_confidence']:.1%}) - "
                f"{vit_status}"
            )

            ax.set_title(title, fontsize=10)

        plt.tight_layout()

        figure_path = (
            OUTPUT_DIR /
            f"seborrheic_images_{start // BATCH_SIZE + 1}.png"
        )

        plt.savefig(
            figure_path,
            dpi=150,
            bbox_inches="tight"
        )

        print(f"Image grid saved: {figure_path}")

        plt.show()
        plt.close(fig)

    del resnet, vit


if __name__ == "__main__":
    main()
