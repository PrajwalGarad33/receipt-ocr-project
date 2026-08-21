import os
import json
import csv


# Dataset location
DATASET_PATH = r"C:\Users\Asus\Downloads\archive (1)\fullDataset"

GDT_PATH = os.path.join(DATASET_PATH, "gdt")
IMAGE_PATH = os.path.join(DATASET_PATH, "images")

# Output file
OUTPUT_FILE = "outputs/receipt_dataset.csv"


# Create outputs folder if it doesn't exist
os.makedirs("outputs", exist_ok=True)


rows = []


# Read every GDT JSON file
for filename in os.listdir(GDT_PATH):

    if not filename.endswith(".json"):
        continue

    filepath = os.path.join(GDT_PATH, filename)

    with open(filepath, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Get receipt number
    receipt_id = os.path.splitext(filename)[0]

    # Corresponding image
    image_name = receipt_id + ".jpg"
    image_path = os.path.join(IMAGE_PATH, image_name)

    # Add information
    row = {
        "image": image_path,
        "company": data.get("company", ""),
        "date": data.get("date", ""),
        "address": data.get("address", ""),
        "total": data.get("total", "")
    }

    rows.append(row)


# Write CSV file
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:

    fieldnames = [
        "image",
        "company",
        "date",
        "address",
        "total"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(rows)


print("================================")
print("DATASET CSV CREATED")
print("================================")

print("Total receipts:", len(rows))
print("Saved to:", OUTPUT_FILE)