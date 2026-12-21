from pathlib import Path
from PIL import Image, ImageOps

project_root = Path(__file__).resolve().parents[2]

source_path = (
    project_root / "datasets" / "images" / "cleaned"
)

destination_path = (
    project_root / "datasets" / "images" / "processed"
)

categories = ["healthy", "lumpy", "foot-and-mouth"]

image_extensions = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

image_size = (224, 224)

print("\nSMARTLIVESTOCK - IMAGE PREPROCESSING")
print("=" * 50)

for category in categories:

    source_folder = source_path / category
    destination_folder = destination_path / category

    destination_folder.mkdir(parents=True, exist_ok=True)

    processed = 0
    failed = 0

    for image_path in source_folder.iterdir():

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in image_extensions:
            continue

        try:
            with Image.open(image_path) as img:

                # Correct image orientation
                img = ImageOps.exif_transpose(img)

                # Convert to RGB
                img = img.convert("RGB")

                # Resize while maintaining aspect ratio
                img.thumbnail(
                    image_size,
                    Image.Resampling.LANCZOS
                )

                # Create 224 x 224 background
                canvas = Image.new(
                    "RGB",
                    image_size,
                    (0, 0, 0)
                )

                # Center the resized image
                x = (224 - img.width) // 2
                y = (224 - img.height) // 2

                canvas.paste(img, (x, y))

                # Save processed image
                output_file = (
                    destination_folder / f"{image_path.stem}.jpg"
                )

                canvas.save(output_file, quality=95)

                processed += 1

        except Exception as error:

            print("Failed:", image_path.name, error)
            failed += 1

    print(f"\nCategory: {category}")
    print("Processed:", processed)
    print("Failed:", failed)

print("\nPREPROCESSING COMPLETED")
print("Output location:", destination_path)
print("=" * 50)