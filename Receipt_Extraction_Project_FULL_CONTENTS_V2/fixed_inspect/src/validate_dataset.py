import os
import csv
from pathlib import Path

# ==========================================
# FILE PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = str(PROJECT_ROOT / "outputs" / "receipt_extracted.csv")

# ==========================================
# READ EXTRACTED CSV
# ==========================================

rows = []

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        rows.append(row)


# ==========================================
# VALIDATION
# ==========================================

total_receipts = len(rows)

missing_company = 0
missing_date = 0
missing_address = 0
missing_total = 0

complete_records = 0


for row in rows:

    company = row.get("company", "").strip()
    date = row.get("date", "").strip()
    address = row.get("address", "").strip()
    total = row.get("total", "").strip()

    if not company:
        missing_company += 1

    if not date:
        missing_date += 1

    if not address:
        missing_address += 1

    if not total:
        missing_total += 1

    if company and date and address and total:
        complete_records += 1


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("=" * 60)
print("RECEIPT DATASET VALIDATION")
print("=" * 60)

print("Total receipts       :", total_receipts)

print("-" * 60)

print("Missing company      :", missing_company)
print("Missing date         :", missing_date)
print("Missing address      :", missing_address)
print("Missing total        :", missing_total)

print("-" * 60)

print("Complete records     :", complete_records)

if total_receipts > 0:

    accuracy = (
        complete_records / total_receipts
    ) * 100

    print(
        "Complete record rate :",
        round(accuracy, 2),
        "%"
    )

print("=" * 60)


# ==========================================
# SHOW FIRST 10 RECORDS
# ==========================================

print("\nFIRST 10 EXTRACTED RECORDS")
print("=" * 60)

for i, row in enumerate(rows[:10], start=1):

    print(f"\nReceipt {i}")

    print("Image   :", row.get("image", ""))
    print("Company :", row.get("company", ""))
    print("Date    :", row.get("date", ""))
    print("Address :", row.get("address", ""))
    print("Total   :", row.get("total", ""))

print("\n" + "=" * 60)