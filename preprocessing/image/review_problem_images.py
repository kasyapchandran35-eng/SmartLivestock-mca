from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import hashlib

project_root = Path(__file__).resolve().parents[2]

dataset_path = (
    project_root / "datasets" / "images"
    / "cattle_kaggle_raw" / "Cows datasets"
)

categories = ["healthy", "lumpy", "foot-and-mouth"]

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

small_images = []
image_hashes = {}

# Find small images and duplicate pairs
for category in categories:

    folder = dataset_path / category

    for path in folder.rglob("*"):

        if not path.is_file() or path.suffix.lower() not in extensions:
            continue

        try:
            with Image.open(path) as img:
                width, height = img.size

            if width < 150 or height < 150:
                small_images.append((category, path))

            file_hash = hashlib.md5(path.read_bytes()).hexdigest()

            image_hashes.setdefault(file_hash, []).append(path)

        except Exception:
            pass

# Display small images
print("\nSMALL IMAGE REVIEW")
print("=" * 45)

fig, axes = plt.subplots(6, 4, figsize=(15, 16))
axes = axes.flatten()

for index, (category, path) in enumerate(small_images):

    with Image.open(path) as img:
        axes[index].imshow(img.convert("RGB"))

    axes[index].set_title(f"{category}\n{path.name}")
    axes[index].axis("off")

for index in range(len(small_images), len(axes)):
    axes[index].axis("off")

plt.tight_layout()

output_path = project_root / "outputs" / "small_image_review.png"
plt.savefig(output_path, dpi=150)
plt.show()

# Display duplicate pairs
print("\nDUPLICATE IMAGE PAIRS")
print("=" * 45)

for paths in image_hashes.values():

    if len(paths) > 1:
        for path in paths:
            print(path.relative_to(dataset_path))

print("\nReview image saved to:", output_path)