"""
Item Extraction & Diagnostic Analysis Tool (v4)
================================================
Processes all 967 OCR receipt files and extracts structured item tables:
  - Item / Product Name
  - Quantity
  - Price
  - Amount

Conservative Item Extraction Rule:
  - If reliable item information cannot be detected, returns "No items found".
  - Does NOT invent fake items.
  - Rejects false positives (addresses, metadata like TEL/FAX/TABLE, card details, barcodes).

Saves structured item extractions to:
  outputs/receipt_items_extracted.json
"""

import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List

# Ensure src directory is in sys.path
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import receipt_pipeline

PROJECT_ROOT = SRC_DIR.parent
OCR_DIR = PROJECT_ROOT / "outputs" / "ocr_text"
OUTPUT_JSON = PROJECT_ROOT / "outputs" / "receipt_items_extracted.json"


def run_item_extraction_benchmark() -> None:
    ocr_files = sorted(OCR_DIR.glob("*.txt"))
    if not ocr_files:
        print(f"Error: No OCR text files found in {OCR_DIR}")
        return

    print("=" * 70)
    print("RUNNING CONSERVATIVE ITEM EXTRACTION (v4)")
    print("=" * 70)
    print(f"Total OCR files to evaluate: {len(ocr_files)}")
    print("=" * 70)

    results: Dict[str, Dict] = {}
    with_items = 0
    without_items = 0
    total_items = 0

    for i, file_path in enumerate(ocr_files, start=1):
        image_name = file_path.stem + ".jpg"
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        lines = [receipt_pipeline.clean_text(x) for x in text.splitlines() if receipt_pipeline.clean_text(x)]

        items = receipt_pipeline.extract_items(lines)

        results[image_name] = {
            "image": image_name,
            "items_found": bool(items),
            "items_count": len(items),
            "items": items if items else "No items found",
        }

        if items:
            with_items += 1
            total_items += len(items)
        else:
            without_items += 1

    # Save to JSON
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print Summary Report
    print("\n" + "=" * 70)
    print("ITEM EXTRACTION SUMMARY REPORT")
    print("=" * 70)
    print(f"Total receipts evaluated    : {len(ocr_files)}")
    print(f"Receipts with items found   : {with_items} ({with_items / len(ocr_files) * 100:.2f}%)")
    print(f"Receipts with NO items      : {without_items} ({without_items / len(ocr_files) * 100:.2f}%)")
    print(f"Total items extracted       : {total_items}")
    print(f"Average items per detection : {total_items / max(with_items, 1):.2f}")
    print(f"Results saved to            : {OUTPUT_JSON}")
    print("=" * 70)

    # Show first 15 receipts with items
    print("\nSAMPLE ITEM DETECTIONS (First 15 Receipts with Items):")
    print("-" * 70)
    shown = 0
    for image_name, data in results.items():
        if data["items_found"] and isinstance(data["items"], list):
            shown += 1
            print(f"\n[{shown}] Receipt: {image_name} ({len(data['items'])} items)")
            for j, itm in enumerate(data["items"], 1):
                amt_str = f" | Amount: {itm['amount']}" if itm.get("amount") else ""
                print(f"    {j}. {itm['item']}")
                print(f"       Quantity: {itm['quantity']} | Price: {itm['price']}{amt_str}")
            if shown >= 15:
                break
    print("\n" + "=" * 70)


if __name__ == "__main__":
    run_item_extraction_benchmark()
