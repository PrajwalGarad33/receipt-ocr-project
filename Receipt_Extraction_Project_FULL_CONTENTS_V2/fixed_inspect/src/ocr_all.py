import os
import pytesseract
from PIL import Image

# Tesseract location
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Dataset image folder
IMAGE_DIR = r"C:\Users\Asus\Downloads\archive (1)\fullDataset\images"

# Output folder
OUTPUT_DIR = r"outputs\ocr_text"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Get all JPG images
image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print("=" * 50)
print("STARTING OCR")
print("=" * 50)
print("Total images:", len(image_files))

for i, image_file in enumerate(image_files, start=1):

    image_path = os.path.join(IMAGE_DIR, image_file)

    # Open image
    image = Image.open(image_path)

    # OCR
    text = pytesseract.image_to_string(image)

    # Save OCR text
    output_name = os.path.splitext(image_file)[0] + ".txt"
    output_path = os.path.join(OUTPUT_DIR, output_name)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(text)

    print(f"[{i}/{len(image_files)}] {image_file}")

print("=" * 50)
print("OCR COMPLETED")
print("Saved to:", OUTPUT_DIR)
print("=" * 50)