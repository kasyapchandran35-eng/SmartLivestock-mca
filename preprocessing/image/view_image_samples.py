import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import random

project_root = Path(__file__).resolve().parents[2]

dataset_path = (
    project_root
    / "datasets"
    / "images"
    / "cattle_kaggle_raw"
    / "Cows datasets"
)

categories = ["healthy", "lumpy", "foot-and-mouth"]

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

plt.figure(figsize=(12, 10))

for row, category in enumerate(categories):

    folder = dataset_path / category

    images = [
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    ]

    samples = random.sample(images, min(5, len(images)))

    for col, image_path in enumerate(samples):

        try:
            image = Image.open(image_path).convert("RGB")

            plt.subplot(3, 5, row * 5 + col + 1)
            plt.imshow(image)
            plt.title(category)
            plt.axis("off")

        except Exception as error:
            print("Could not open:", image_path.name, error)

plt.tight_layout()

output_path = project_root / "outputs" / "image_samples.png"

plt.savefig(output_path, dpi=150)
plt.show()

print("\nSample images saved to:", output_path)