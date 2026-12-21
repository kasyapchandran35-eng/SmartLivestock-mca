import pandas as pd
import hashlib
from pathlib import Path
from PIL import Image

# Project directory
project_root = Path(__file__).resolve().parents[2]

# Dataset location
dataset_path = (
    project_root
    / "datasets"
    / "images"
    / "cattle_kaggle_raw"
    / "Cows datasets"
)

# Report location
output_path = project_root / "outputs"

categories = ["healthy", "lumpy", "foot-and-mouth"]

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

records = []
hashes = {}

print("\nSMARTLIVESTOCK - IMAGE QUALITY ANALYSIS")
print("=" * 55)

for category in categories:

    folder = dataset_path / category

    for image_path in folder.rglob("*"):

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in extensions:
            continue

        try:
            # Read image dimensions
            with Image.open(image_path) as img:
                width, height = img.size
                img.verify()

            # Calculate image hash
            file_hash = hashlib.md5(
                image_path.read_bytes()
            ).hexdigest()

            duplicate = file_hash in hashes

            if not duplicate:
                hashes[file_hash] = str(image_path)

            small_image = width < 150 or height < 150

            records.append({
                "Category": category,
                "Image": image_path.name,
                "Width": width,
                "Height": height,
                "Corrupted": False,
                "Duplicate": duplicate,
                "Small_Image": small_image
            })

        except Exception:

            records.append({
                "Category": category,
                "Image": image_path.name,
                "Width": None,
                "Height": None,
                "Corrupted": True,
                "Duplicate": False,
                "Small_Image": False
            })

# Create report
df = pd.DataFrame(records)

report_file = output_path / "image_quality_report.csv"

df.to_csv(report_file, index=False)

# Display summary
print("\nCATEGORY-WISE IMAGE SUMMARY")

for category in categories:

    category_df = df[df["Category"] == category]

    print(f"\n{category}")
    print("Total images:", len(category_df))
    print("Corrupted:", category_df["Corrupted"].sum())
    print("Duplicates:", category_df["Duplicate"].sum())
    print("Small images:", category_df["Small_Image"].sum())

print("\nOVERALL SUMMARY")
print("-" * 40)

print("Total images:", len(df))
print("Corrupted images:", df["Corrupted"].sum())
print("Duplicate images:", df["Duplicate"].sum())
print("Small images:", df["Small_Image"].sum())
print("Valid images:", (~df["Corrupted"]).sum())

print("\nReport saved to:")
print(report_file)

print("\nANALYSIS COMPLETED")
print("=" * 55)