from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

project_root = Path(__file__).resolve().parents[2]

source_path = (
    project_root / "datasets" / "images" / "processed"
)

destination_path = (
    project_root / "datasets" / "images" / "split"
)

categories = ["healthy", "lumpy", "foot-and-mouth"]

print("\nSMARTLIVESTOCK - DATASET SPLITTING")
print("=" * 50)

for category in categories:

    category_path = source_path / category

    images = list(category_path.glob("*.jpg"))

    # 70% training, 30% temporary
    train_images, temporary = train_test_split(
        images,
        test_size=0.30,
        random_state=42
    )

    # Divide temporary into 15% validation and 15% testing
    val_images, test_images = train_test_split(
        temporary,
        test_size=0.50,
        random_state=42
    )

    groups = {
        "train": train_images,
        "validation": val_images,
        "test": test_images
    }

    print(f"\nCategory: {category}")

    for group, files in groups.items():

        output_folder = (
            destination_path / group / category
        )

        output_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        for image in files:
            shutil.copy2(
                image,
                output_folder / image.name
            )

        print(f"{group}: {len(files)} images")

print("\nDATASET SPLITTING COMPLETED")
print("Location:", destination_path)
print("=" * 50)