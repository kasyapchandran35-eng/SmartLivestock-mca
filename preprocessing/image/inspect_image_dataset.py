from pathlib import Path

project_root = Path(__file__).resolve().parents[2]

dataset_path = (
    project_root
    / "datasets"
    / "images"
    / "cattle_kaggle_raw"
)

print("\nIMAGE DATASET FOLDER STRUCTURE")
print("=" * 50)

for folder in sorted(dataset_path.rglob("*")):

    if folder.is_dir():

        images = [
            f for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in
            [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        ]

        relative_path = folder.relative_to(dataset_path)

        print(f"{relative_path}  -->  {len(images)} images")

print("\nINSPECTION COMPLETED")