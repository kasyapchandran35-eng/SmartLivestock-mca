from pathlib import Path
from collections import Counter
import hashlib

project_root = Path(__file__).resolve().parents[2]

dataset_path = (
    project_root / "datasets" / "images" / "cleaned"
)

categories = ["healthy", "lumpy", "foot-and-mouth"]

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

all_hashes = []

print("\nCLEANED DATASET VERIFICATION")
print("=" * 50)

total = 0

for category in categories:

    folder = dataset_path / category

    images = [
        file for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in extensions
    ]

    total += len(images)

    print(f"{category}: {len(images)} images")

    for image in images:

        file_hash = hashlib.md5(
            image.read_bytes()
        ).hexdigest()

        all_hashes.append(file_hash)

duplicates = [
    image_hash
    for image_hash, count in Counter(all_hashes).items()
    if count > 1
]

print("\nFINAL SUMMARY")
print("-" * 40)
print("Total cleaned images:", total)
print("Duplicate images:", len(duplicates))

print("\nVERIFICATION COMPLETED")
print("=" * 50)