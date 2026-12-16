
from pathlib import Path
import pandas as pd
import kagglehub

DATASET_ID = "nodoubttome/skin-cancer9-classesisic"

dataset_path = Path(
    kagglehub.dataset_download(DATASET_ID)
)

manifest_path = Path("data/split_manifest.csv")

manifest = pd.read_csv(manifest_path)

print("\nMANIFEST COLUMNS")
print(manifest.columns.tolist())

print("\nSPLIT DISTRIBUTION")
print(
    manifest.groupby(["split", "class_name"])
    .size()
    .unstack(fill_value=0)
    if "class_name" in manifest.columns
    else manifest.groupby(["split", "label"]).size()
)

print("\nSEBORRHEIC KERATOSIS IMAGE PATHS")

target = manifest[
    manifest["filepath"].str.contains(
        "seborrheic keratosis",
        case=False,
        na=False
    )
]

print(target[["filepath", "split"]].to_string(index=False))

print("\nDATASET ROOT CONTENTS")

for item in dataset_path.iterdir():
    print(item.name)

print("\nSEARCHING FOR METADATA FILES")

extensions = {".csv", ".json", ".xlsx", ".txt"}

for file in dataset_path.rglob("*"):
    if file.is_file() and file.suffix.lower() in extensions:
        print(file.relative_to(dataset_path))

print("\nAUDIT COMPLETE")
