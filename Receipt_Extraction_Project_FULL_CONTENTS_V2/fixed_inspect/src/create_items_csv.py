import json
import csv
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

input_file = os.path.join(BASE_DIR, "outputs", "receipt_items_extracted.json")
output_file = os.path.join(BASE_DIR, "outputs", "items.csv")

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

rows = []

for image, receipt in data.items():

    items = receipt.get("items", [])

    # Skip receipts where no items were found
    if not isinstance(items, list):
        continue

    for item in items:
        rows.append({
            "image": image,
            "item_name": item.get("item", ""),
            "quantity": item.get("quantity", ""),
            "price": item.get("price", ""),
            "amount": item.get("amount", "")
        })

with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["image", "item_name", "quantity", "price", "amount"]
    )

    writer.writeheader()
    writer.writerows(rows)

print(f"Created: {output_file}")
print(f"Total item records: {len(rows)}")