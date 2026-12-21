import shutil
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]

source_path = (
    project_root / "datasets" / "images"
    / "cattle_kaggle_raw" / "Cows datasets"
)

destination_path = (
    project_root / "datasets" / "images"
    / "cleaned"
)

categories = ["healthy", "lumpy", "foot-and-mouth"]

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Exclude both copies of the conflicting duplicate
excluded_files = {
    ("lumpy", "img1025.jpg"),
    ("foot-and-mouth", "img1025.jpg")
}

print("\nCREATING CLEANED IMAGE DATASET")
print("=" * 50)

for category in categories:

    source_folder = source_path / category
    destination_folder = destination_path / category

    destination_folder.mkdir(parents=True, exist_ok=True)

    copied = 0
    excluded = 0

    for image_path in source_folder.rglob("*"):

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in extensions:
            continue

        if (category, image_path.name) in excluded_files:
            excluded += 1
            continue

        shutil.copy2(
            image_path,
            destination_folder / image_path.name
        )

        copied += 1

    print(f"\n{category}")
    print("Images copied:", copied)
    print("Images excluded:", excluded)

print("\nCLEANED DATASET CREATED")
print("Location:", destination_path)
print("=" * 50)