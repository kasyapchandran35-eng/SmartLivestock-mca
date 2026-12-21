from pathlib import Path
import hashlib

project_root = Path(__file__).resolve().parents[2]

dataset_path = (
    project_root / "datasets" / "images"
    / "cattle_kaggle_raw" / "Cows datasets"
)

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

image_hashes = {}

for path in dataset_path.rglob("*"):

    if not path.is_file() or path.suffix.lower() not in image_extensions:
        continue

    file_hash = hashlib.md5(path.read_bytes()).hexdigest()

    image_hashes.setdefault(file_hash, []).append(path)

print("\nDUPLICATE IMAGE REPORT")
print("=" * 45)

found = False

for paths in image_hashes.values():

    if len(paths) > 1:
        found = True

        print("\nDuplicate copies:")

        for path in paths:
            print(path.relative_to(dataset_path))

if not found:
    print("No duplicate images found.")

print("\nCHECK COMPLETED")