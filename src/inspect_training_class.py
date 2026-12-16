
from pathlib import Path

import kagglehub
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

DATASET_ID = "nodoubttome/skin-cancer9-classesisic"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "split_manifest.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "error_inspection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAME = "seborrheic keratosis"

IMAGES_PER_PAGE = 20
COLUMNS = 4


def main():

    dataset_root = Path(
        kagglehub.dataset_download(DATASET_ID)
    )

    manifest = pd.read_csv(MANIFEST_PATH)

    train_images = manifest[
        (manifest["split"] == "train")
        & (manifest["class_name"] == CLASS_NAME)
    ].copy()

    print(f"Found {len(train_images)} training images.")

    for page_number, start in enumerate(
        range(0, len(train_images), IMAGES_PER_PAGE), start=1
    ):

        batch = train_images.iloc[
            start:start + IMAGES_PER_PAGE
        ]

        rows = (len(batch) + COLUMNS - 1) // COLUMNS

        fig, axes = plt.subplots(
            rows,
            COLUMNS,
            figsize=(16, 4 * rows)
        )

        axes = axes.flatten()

        for ax, (_, record) in zip(axes, batch.iterrows()):

            image_path = dataset_root / record["filepath"]

            image = Image.open(image_path).convert("RGB")

            ax.imshow(image)
            ax.set_title(
                Path(record["filepath"]).name,
                fontsize=9
            )
            ax.axis("off")

        for ax in axes[len(batch):]:
            ax.axis("off")

        fig.suptitle(
            f"{CLASS_NAME} — Training images "
            f"(Page {page_number})",
            fontsize=15
        )

        plt.tight_layout()

        output_path = (
            OUTPUT_DIR /
            f"seborrheic_training_page_{page_number}.png"
        )

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
