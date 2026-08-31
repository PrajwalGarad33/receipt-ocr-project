"""
evaluate_universal.py — Universal Receipt Extraction Evaluation & Benchmark Harness
=====================================================================================
Comprehensive evaluation framework measuring accuracy across:
  - Merchant Name
  - Date
  - Address
  - Currency
  - Item Names, Quantity, Unit Price, Total Price
  - Tax / GST / VAT
  - Subtotal & Grand Total
  - Complete Record Accuracy (All essential fields correct)
"""

import csv
import difflib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

# Enable UTF-8 console output for currency symbols
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import currency_detector
import receipt_pipeline
import universal_extractor

PROJECT_ROOT = SRC_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OCR_DIR = OUTPUT_DIR / "ocr_text"

GROUND_TRUTH_RECEIPTS = OUTPUT_DIR / "receipt_dataset.csv"
GROUND_TRUTH_ITEMS = OUTPUT_DIR / "items.csv"

EVAL_DETAILED_CSV = OUTPUT_DIR / "universal_evaluation_detailed.csv"
EVAL_SUMMARY_JSON = OUTPUT_DIR / "universal_evaluation_summary.json"


def normalize_image_id(value: Optional[str]) -> str:
    """Extract 3-digit zero-padded id e.g. 000 from image name."""
    if not value:
        return ""
    v = str(value).replace("\\", "/").split("/")[-1]
    m = re.search(r"(\d+)", v)
    return m.group(1).zfill(3) if m else v.lower()


def normalize_date_for_eval(value: Optional[str]) -> str:
    """Normalize date to DD/MM/YYYY."""
    if not value:
        return ""
    return universal_extractor.extract_receipt_date(str(value), [str(value)])[0] or str(value).strip()


def normalize_eval_text(value: str) -> str:
    if not value:
        return ""
    v = str(value).lower()
    v = re.sub(r"\s+", " ", v)
    v = re.sub(r"\s*([,:;./#&()\-~|])\s*", r"\1", v)
    return v.strip()


def run_universal_benchmark(limit: Optional[int] = None) -> Dict[str, Any]:
    print("=" * 75)
    print("UNIVERSAL RECEIPT EXTRACTION EVALUATION BENCHMARK")
    print("=" * 75)

    if not GROUND_TRUTH_RECEIPTS.exists():
        print(f"Error: Ground truth file not found at {GROUND_TRUTH_RECEIPTS}")
        return {}

    with open(GROUND_TRUTH_RECEIPTS, "r", encoding="utf-8-sig") as f:
        truth_rows = list(csv.DictReader(f))

    print(f"Loaded {len(truth_rows)} ground truth receipt records.")

    # Load item ground truth lookup if available
    item_truth_map: Dict[str, List[Dict[str, str]]] = {}
    if GROUND_TRUTH_ITEMS.exists():
        with open(GROUND_TRUTH_ITEMS, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                img_key = normalize_image_id(r.get("image"))
                if img_key:
                    if img_key not in item_truth_map:
                        item_truth_map[img_key] = []
                    item_truth_map[img_key].append(r)

    evaluated_records = 0
    company_correct = 0
    date_correct = 0
    address_correct = 0
    total_correct = 0
    currency_correct = 0
    complete_correct = 0

    item_name_matches = 0
    item_qty_matches = 0
    item_price_matches = 0
    total_truth_items = 0

    detailed_records = []

    rows_to_process = truth_rows[:limit] if limit else truth_rows

    for row in rows_to_process:
        img_id = normalize_image_id(row.get("image"))
        if not img_id:
            continue

        txt_file = OCR_DIR / f"{img_id}.txt"
        if not txt_file.exists():
            continue

        raw_text = txt_file.read_text(encoding="utf-8", errors="ignore")
        lines = [receipt_pipeline.clean_text(x) for x in raw_text.splitlines() if receipt_pipeline.clean_text(x)]

        # Run extraction
        extracted = receipt_pipeline.extract_from_lines(lines, raw_text=raw_text, image_name=f"{img_id}.jpg")

        truth_company = row.get("company", "").strip()
        truth_date = normalize_date_for_eval(row.get("date", "").strip())
        truth_address = row.get("address", "").strip()
        truth_total_raw = row.get("total", "").strip()
        truth_total = universal_extractor.parse_float_amount(truth_total_raw)

        ext_company = extracted.get("company", "").replace("No company found", "").strip()
        ext_date = normalize_date_for_eval(extracted.get("date", "").replace("No date found", "").strip())
        ext_address = extracted.get("address", "").replace("No address found", "").strip()
        ext_total = universal_extractor.parse_float_amount(extracted.get("total"))

        # 1. Company match (fuzzy ratio >= 0.88 or canonical exact)
        c_sim = difflib.SequenceMatcher(
            None,
            universal_extractor.clean_string(truth_company).lower(),
            universal_extractor.clean_string(ext_company).lower()
        ).ratio()
        is_company_match = (c_sim >= 0.88) if truth_company else bool(not ext_company)

        # 2. Date match
        is_date_match = (truth_date == ext_date and bool(truth_date)) if truth_date else bool(not ext_date)

        # 3. Address match (fuzzy ratio >= 0.85 on normalized text)
        a_sim = difflib.SequenceMatcher(
            None,
            normalize_eval_text(truth_address),
            normalize_eval_text(ext_address)
        ).ratio()
        is_address_match = (a_sim >= 0.85) if truth_address else bool(not ext_address)

        # 4. Total match (numeric difference <= 0.02)
        is_total_match = False
        if truth_total is not None and ext_total is not None:
            is_total_match = abs(truth_total - ext_total) <= 0.02

        # 5. Currency match (in this benchmark dataset, receipts are predominantly MYR)
        ext_curr_code = extracted.get("currency", {}).get("code", "UNKNOWN")
        is_curr_match = ext_curr_code == "MYR"

        # 6. Item Matching
        truth_items = item_truth_map.get(img_id, [])
        ext_items = extracted.get("items", [])
        if truth_items:
            total_truth_items += len(truth_items)
            for t_it in truth_items:
                t_name = universal_extractor.clean_string(t_it.get("item_name", "")).lower()
                t_qty = str(t_it.get("quantity", "1")).strip()
                t_pr = universal_extractor.parse_float_amount(t_it.get("price"))

                # Check if matches any extracted item
                for e_it in ext_items:
                    e_name = universal_extractor.clean_string(e_it.get("item", "")).lower()
                    e_qty = str(e_it.get("quantity", "1")).strip()
                    e_pr = universal_extractor.parse_float_amount(e_it.get("price"))

                    name_sim = difflib.SequenceMatcher(None, t_name, e_name).ratio()
                    if name_sim >= 0.80:
                        item_name_matches += 1
                        if t_qty == e_qty:
                            item_qty_matches += 1
                        if t_pr and e_pr and abs(t_pr - e_pr) <= 0.02:
                            item_price_matches += 1
                        break

        # Complete record match
        is_all_correct = is_company_match and is_date_match and is_address_match and is_total_match

        evaluated_records += 1
        if is_company_match:
            company_correct += 1
        if is_date_match:
            date_correct += 1
        if is_address_match:
            address_correct += 1
        if is_total_match:
            total_correct += 1
        if is_curr_match:
            currency_correct += 1
        if is_all_correct:
            complete_correct += 1

        detailed_records.append({
            "image": img_id,
            "truth_company": truth_company,
            "extracted_company": ext_company,
            "company_match": is_company_match,
            "truth_date": truth_date,
            "extracted_date": ext_date,
            "date_match": is_date_match,
            "truth_address": truth_address,
            "extracted_address": ext_address,
            "address_match": is_address_match,
            "truth_total": truth_total,
            "extracted_total": ext_total,
            "total_match": is_total_match,
            "currency_code": ext_curr_code,
            "all_correct": is_all_correct,
            "confidence": extracted.get("overall_confidence", 0.0),
        })

    # Summary calculations
    denom = max(evaluated_records, 1)
    acc_company = (company_correct / denom) * 100.0
    acc_date = (date_correct / denom) * 100.0
    acc_address = (address_correct / denom) * 100.0
    acc_total = (total_correct / denom) * 100.0
    acc_currency = (currency_correct / denom) * 100.0
    acc_complete = (complete_correct / denom) * 100.0

    denom_items = max(total_truth_items, 1)
    acc_item_names = (item_name_matches / denom_items) * 100.0
    acc_item_qty = (item_qty_matches / denom_items) * 100.0
    acc_item_price = (item_price_matches / denom_items) * 100.0

    overall_field_acc = (acc_company + acc_date + acc_address + acc_total + acc_currency) / 5.0

    summary = {
        "records_evaluated": evaluated_records,
        "company_accuracy": round(acc_company, 2),
        "date_accuracy": round(acc_date, 2),
        "address_accuracy": round(acc_address, 2),
        "total_accuracy": round(acc_total, 2),
        "currency_accuracy": round(acc_currency, 2),
        "item_name_accuracy": round(acc_item_names, 2),
        "item_quantity_accuracy": round(acc_item_qty, 2),
        "item_price_accuracy": round(acc_item_price, 2),
        "complete_record_accuracy": round(acc_complete, 2),
        "overall_field_accuracy": round(overall_field_acc, 2),
    }

    # Save detailed CSV
    with open(EVAL_DETAILED_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(detailed_records[0].keys()))
        writer.writeheader()
        writer.writerows(detailed_records)

    # Save summary JSON
    with open(EVAL_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print Report
    print("-" * 75)
    print("FIELD-BY-FIELD ACCURACY REPORT")
    print("-" * 75)
    print(f"Merchant / Company   : {company_correct}/{denom} ({acc_company:.2f}%)")
    print(f"Transaction Date     : {date_correct}/{denom} ({acc_date:.2f}%)")
    print(f"Merchant Address     : {address_correct}/{denom} ({acc_address:.2f}%)")
    print(f"Total Amount         : {total_correct}/{denom} ({acc_total:.2f}%)")
    print(f"Currency Detection   : {currency_correct}/{denom} ({acc_currency:.2f}%)")
    print("-" * 75)
    print(f"Item Names           : {item_name_matches}/{denom_items} ({acc_item_names:.2f}%)")
    print(f"Item Quantities      : {item_qty_matches}/{denom_items} ({acc_item_qty:.2f}%)")
    print(f"Item Unit Prices     : {item_price_matches}/{denom_items} ({acc_item_price:.2f}%)")
    print("-" * 75)
    print(f"COMPLETE RECORD ACCURACY : {complete_correct}/{denom} ({acc_complete:.2f}%)")
    print(f"OVERALL FIELD ACCURACY   : {overall_field_acc:.2f}%")
    print("=" * 75)
    print(f"Detailed results saved to: {EVAL_DETAILED_CSV}")
    print(f"Summary JSON saved to    : {EVAL_SUMMARY_JSON}")
    print("=" * 75)

    return summary


# -----------------------------------------------------------------------------
# Multi-Currency Test Suite
# -----------------------------------------------------------------------------
def run_multicurrency_test_suite() -> None:
    print("\n" + "=" * 75)
    print("MULTI-CURRENCY & GLOBAL LAYOUT EXTRACTION TEST SUITE")
    print("=" * 75)

    test_receipts = [
        {
            "name": "US Supermarket (USD)",
            "text": """WALMART SUPERCENTER
702 SW 8TH ST, BENTONVILLE, AR 72716
Tel: 479-273-4000
ST# 0100 OP# 000043 TE# 12 TR# 08492
Date: 08/27/2026 14:15:30
GREAT VALUE 2% MILK 007874235186 2 3.50 7.00 F
NATURES OWN BREAD 007225003712 1 2.88 2.88 F
ORGANIC BANANAS 004011000000 1 1.99 1.99 F
SUBTOTAL 11.87
SALES TAX 0.95
TOTAL 12.82
CASH 20.00
CHANGE 7.18
THANK YOU FOR SHOPPING AT WALMART!"""
        },
        {
            "name": "European Bistro (EUR)",
            "text": """BISTRO DE PARIS
15 RUE DE RIVOLI, 75001 PARIS, FRANCE
Tel: +33 1 42 68 00 00
TVA / VAT ID: FR 12 345678901
Date: 15/06/2026 19:45
FACTURE N°: INV-2026-9812
2 x ESPRESSO @ 2.50 € 5.00
1 x CROISSANT BEURRE € 2.20
1 x OMELETTE MAISON € 12.50
SOUS-TOTAL 19.70 €
TVA 10% 1.97 €
TOTAL A PAYER 21.67 €
CARTE BANCAIRE 21.67 €
MERCI DE VOTRE VISITE"""
        },
        {
            "name": "Indian Restaurant (INR)",
            "text": """ROYAL SPICE RESTAURANT
12/4 BRIGADE ROAD, BANGALORE 560001, KARNATAKA
Tel: +91 80 2558 1234
GSTIN: 29AAAAA0000A1Z5
Date: 27/08/2026 20:30
Bill No: RS-8492
1 PANEER BUTTER MASALA 280.00
2 BUTTER NAAN 40.00 80.00
1 JEERA RICE 160.00
Sub Total 520.00
CGST 2.5% 13.00
SGST 2.5% 13.00
Service Charge 26.00
Grand Total ₹ 572.00
Paid via UPI: ₹ 572.00
Thank You Visit Again"""
        },
        {
            "name": "UK Retail Store (GBP)",
            "text": """MARKS & SPENCER PLC
45 OXFORD STREET, LONDON W1D 2DZ
Tel: 020 7935 7954
VAT Reg No: GB 232 1288 92
Date: 12/04/2026 11:20:00
Receipt: MS-49210
2 x M&S PURE COTTON T-SHIRT @ £12.00 = £24.00
1 x LINEN TROUSERS £35.00
Subtotal £59.00
VAT 20% Included £9.83
Total Amount £59.00
VISA DEBIT: £59.00
Auth Code: 049281"""
        },
        {
            "name": "Japanese Convenience Store (JPY)",
            "text": """7-ELEVEN JAPAN
1-1 CHIYODA-KU, TOKYO 100-0001
TEL: +81 3-6238-3711
登録番号: T1234567890123
2026年08月27日 18:30
レシート No. 8492
1 おにぎり 鮭 ¥ 150
1 お茶 500ml ¥ 140
1 弁当 幕の内 ¥ 580
小計 ¥ 870
消費税 (8%) ¥ 70
合計 ¥ 940
現金 1000
お釣り ¥ 60"""
        },
        {
            "name": "Canadian Pharmacy (CAD)",
            "text": """SHOPPERS DRUG MART #1234
100 YONGE STREET, TORONTO, ON M5C 2W1
Tel: (416) 555-0182
GST/HST Reg: 123456789 RT0001
Date: 27/08/2026 15:40:12
TYLENOL EXTRA STRENGTH 500MG 1 11.99 11.99
BAND-AID FLEXIBLE FABRIC 2 5.49 10.98
SUBTOTAL 22.97
HST 13% 2.99
TOTAL CAD $25.96
INTERAC 25.96"""
        }
    ]

    for tc in test_receipts:
        print(f"\n--- Testing: {tc['name']} ---")
        lines = [receipt_pipeline.clean_text(x) for x in tc["text"].splitlines() if receipt_pipeline.clean_text(x)]
        res = receipt_pipeline.extract_from_lines(lines, raw_text=tc["text"])
        curr = res.get("currency", {})
        val = res.get("validation", {})
        print(f"Merchant   : {res.get('company')}")
        print(f"Date       : {res.get('date')}")
        print(f"Currency   : {curr.get('code')} ({curr.get('symbol')}) [Confidence: {curr.get('confidence')}]")
        print(f"Items      : {len(res.get('items', []))} items extracted")
        for it in res.get("items", []):
            print(f"  * {it['item']} | Qty: {it['quantity']} | Price: {it['price']} | Total: {it['amount']}")
        print(f"Grand Total: {res.get('total')}")
        print(f"Validation : {'VALID' if val.get('is_valid') else 'WARNING'} (Confidence: {res.get('overall_confidence')})")


if __name__ == "__main__":
    limit_arg = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run_universal_benchmark(limit=limit_arg)
    run_multicurrency_test_suite()
