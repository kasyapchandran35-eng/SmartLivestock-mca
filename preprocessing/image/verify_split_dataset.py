
from pathlib import Path
import hashlib

project_root = Path(__file__).resolve().parents[2]

split_path = project_root / "datasets" / "images" / "split"

categories = ["healthy", "lumpy", "foot-and-mouth"]
splits = ["train", "validation", "test"]


def calculate_hash(image_path):
    hasher = hashlib.md5()

    with open(image_path, "rb") as file:
        hasher.update(file.read())

    return hasher.hexdigest()


print("\nSMARTLIVESTOCK - SPLIT VERIFICATION")
print("=" * 55)

all_hashes = {
    split: set() for split in splits
}

total_images = 0

for category in categories:

    print(f"\nCategory: {category}")

    for split in splits:

        folder = split_path / split / category

        images = list(folder.glob("*.jpg"))

        print(f"{split}: {len(images)} images")

        total_images += len(images)

        for image in images:
            image_hash = calculate_hash(image)
            all_hashes[split].add(image_hash)


print("\n" + "=" * 55)
print("TOTAL IMAGES:", total_images)

print("\nCHECKING FOR OVERLAPPING IMAGES")

train_val = all_hashes["train"] & all_hashes["validation"]
train_test = all_hashes["train"] & all_hashes["test"]
val_test = all_hashes["validation"] & all_hashes["test"]

print("Train-Validation overlap:", len(train_val))
print("Train-Test overlap:", len(train_test))
print("Validation-Test overlap:", len(val_test))

if not train_val and not train_test and not val_test:
    print("\nSUCCESS: No overlapping images found.")
else:
    print("\nWARNING: Duplicate images found across splits.")

print("\nDATASET VERIFICATION COMPLETED")
print("=" * 55)
