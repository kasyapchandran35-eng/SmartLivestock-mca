import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]

report_path = (
    project_root
    / "outputs"
    / "image_quality_report.csv"
)

df = pd.read_csv(report_path)

print("\nSMARTLIVESTOCK - IMAGE REVIEW")
print("=" * 50)

# Duplicate images
duplicates = df[df["Duplicate"] == True]

print("\n1. DUPLICATE IMAGES")
print("Count:", len(duplicates))

if len(duplicates) > 0:
    print(duplicates[["Category", "Image"]].to_string(index=False))
else:
    print("No duplicates found.")

# Small images
small_images = df[df["Small_Image"] == True]

print("\n2. SMALL IMAGES")
print("Count:", len(small_images))

if len(small_images) > 0:
    print(
        small_images[
            ["Category", "Image", "Width", "Height"]
        ].to_string(index=False)
    )
else:
    print("No small images found.")

print("\nREVIEW COMPLETED")
print("=" * 50)