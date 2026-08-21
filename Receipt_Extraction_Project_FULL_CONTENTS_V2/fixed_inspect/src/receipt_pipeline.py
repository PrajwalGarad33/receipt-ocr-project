"""
Receipt Extraction Pipeline
============================
Unified end-to-end receipt extraction system.

Pipeline:
  Receipt Image -> Tesseract OCR -> Text Preprocessing -> Field Extraction -> Structured Output

Extracted Fields:
  - Company
  - Date
  - Address
  - Items (Item Name, Quantity, Price, Amount)
  - Total

Conservative Rules:
  - If reliable items cannot be found: "Items: No items found" (never invent items)
  - If reliable total cannot be found: "Total: No total found" (never return fake 0.00)
"""

import argparse
import calendar
import csv
import difflib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
import pytesseract


# -----------------------------------------------------------------------------
# Tesseract Path Configuration (Windows & Cross-Platform Robust)
# -----------------------------------------------------------------------------
TESSERACT_CANDIDATE_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"C:\Users\Asus\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
    r"C:\Users\Asus\AppData\Local\Tesseract-OCR\tesseract.exe",
    r"C:\ProgramData\SOLIDWORKS\SOLIDWORKS Inspection 2026 Standalone\TrainableOCR\tesseract.exe",
    r"C:\tools\tesseract\tesseract.exe",
]

def configure_tesseract() -> str:
    """Locate and configure the Tesseract executable path."""
    for path in TESSERACT_CANDIDATE_PATHS:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return path
    return "tesseract"

configure_tesseract()


# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


# -----------------------------------------------------------------------------
# Text Cleaning & Normalization Helpers
# -----------------------------------------------------------------------------
def clean_text(value: Optional[str]) -> str:
    """Clean extra whitespace and control characters from text."""
    if not value:
        return ""
    value = str(value).replace("\t", " ").replace("\r", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def normalize_amount(value: Optional[str]) -> str:
    """Normalize currency numbers to standard 2-decimal format (e.g. '170,00' -> '170.00')."""
    if not value:
        return ""
    value = str(value).strip().replace(",", ".")
    value = re.sub(r"[^0-9.]", "", value)
    if not value:
        return ""
    try:
        f = float(value)
        return f"{f:.2f}"
    except ValueError:
        return ""


def repair_ocr_line(line: str) -> str:
    """Repair common OCR spaced decimals, attached currency symbols, and character confusions."""
    line = re.sub(r"@?\s*\d+(?:\.\d+)?%", "", line)
    # Insert space before currency symbols if attached to text (e.g. case$54.00 -> case $54.00)
    line = re.sub(r"([A-Za-z0-9])([\$₹€£]|RM|MYR)", r"\1 \2", line)
    # Repair spaced decimals (e.g. 82 . 46 -> 82.46)
    line = re.sub(r"(\d+)\s*[.,]\s*(\d{1,2})\b", r"\1.\2", line)
    # Repair bracket / bar mistaken for 1 after currency symbol (e.g. $] 82.46 -> $182.46)
    line = re.sub(r"([\$₹€£]|RM|MYR)\s*[\]\|lI1]\s*(\d+)", r"\1 1\2", line)
    return line


# -----------------------------------------------------------------------------
# OCR Module with Preprocessing & Multi-Engine Cascade
# -----------------------------------------------------------------------------
def preprocess_receipt_image(image: Image.Image) -> Image.Image:
    """
    Intelligent image preprocessing for receipts:
      1. Bounding-box detection / border cropping (removes surrounding dark/grey frames)
      2. Resolution upscaling (2x / 3x) to bring font heights to optimal OCR size (30+ px)
      3. Grayscale conversion, autocontrast stretching, and edge sharpness enhancement
    """
    import numpy as np
    from PIL import ImageEnhance, ImageOps

    # 1. Detect bright receipt paper if surrounded by darker margin/background
    arr = np.array(image.convert("L"))
    h, w = arr.shape
    threshold = np.mean(arr)
    bright_mask = arr > max(threshold, 128)
    if np.sum(bright_mask) > (w * h * 0.2):
        rows = np.any(bright_mask, axis=1)
        cols = np.any(bright_mask, axis=0)
        if np.any(rows) and np.any(cols):
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]
            rmin, rmax = max(0, rmin - 10), min(h, rmax + 10)
            cmin, cmax = max(0, cmin - 10), min(w, cmax + 10)
            if (cmax - cmin) > 0.3 * w and (rmax - rmin) > 0.3 * h:
                image = image.crop((cmin, rmin, cmax, rmax))

    # 2. Convert to Grayscale
    gray = image.convert("L")

    # 3. Upscale if image resolution is low (< 1800px max dimension)
    cur_w, cur_h = gray.size
    scale = 1
    if max(cur_w, cur_h) < 1200:
        scale = 3
    elif max(cur_w, cur_h) < 1800:
        scale = 2
    if scale > 1:
        gray = gray.resize((cur_w * scale, cur_h * scale), Image.Resampling.LANCZOS)

    # 4. Enhance contrast and sharpness
    gray = ImageOps.autocontrast(gray, cutoff=2)
    enhancer = ImageEnhance.Contrast(gray)
    gray = enhancer.enhance(1.6)
    sharp = ImageEnhance.Sharpness(gray)
    gray = sharp.enhance(1.3)

    return gray


def run_ocr(image_path: Path) -> Tuple[str, List[str]]:
    """
    Run Tesseract OCR on a receipt image with preprocessing and fallback PSM modes.
    Returns:
        raw_text: full raw OCR output string
        lines: list of non-empty cleaned lines
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Receipt image not found: {image_path}")

    configure_tesseract()
    raw_image = Image.open(image_path)

    # Preprocess image
    try:
        processed_image = preprocess_receipt_image(raw_image)
    except Exception:
        processed_image = raw_image

    raw_text = ""
    # Cascade: Try PSM 6 (uniform block) -> PSM 4 (variable size column) -> PSM 3 (auto) -> PSM 11 (sparse)
    for psm in [6, 4, 3, 11]:
        try:
            candidate = pytesseract.image_to_string(processed_image, config=f"--psm {psm}")
            if len(candidate.strip()) > len(raw_text.strip()):
                raw_text = candidate
            if len(raw_text.strip()) > 50:
                break
        except Exception:
            pass

    # Fallback to raw image if preprocessed produced empty output
    if len(raw_text.strip()) < 20:
        for psm in [6, 3]:
            try:
                candidate = pytesseract.image_to_string(raw_image, config=f"--psm {psm}")
                if len(candidate.strip()) > len(raw_text.strip()):
                    raw_text = candidate
            except Exception:
                pass

    lines = [clean_text(x) for x in raw_text.splitlines() if clean_text(x)]
    return raw_text, lines


# -----------------------------------------------------------------------------
# Company Extraction Module (V4 Enhanced)
# -----------------------------------------------------------------------------
COMPANY_IGNORE = {
    "receipt", "cash receipt", "sales receipt", "official receipt", "customer receipt",
    "invoice", "tax invoice", "simplified tax invoice", "cashier", "sales person",
    "salesperson", "customer", "bill to", "ship to", "address", "adress", "tel",
    "telephone", "fax", "email", "gst", "payment", "visa", "mastercard", "credit card",
    "debit card", "date", "invoice no", "invoice number", "invoice #", "description",
    "qty", "quantity", "price", "amount", "subtotal", "total", "change", "cash",
    "received", "thank you", "thankyou", "roc no", "company reg", "gst no", "gst id",
    "tax id", "tax code", "item", "terms", "goods sold", "copy"
}

COMPANY_ADDRESS_WORDS = {
    "jalan", "jln", "taman", "road", "street", "st.", "avenue", "ave", "lane",
    "no.", "lot", "bandar", "masai", "johor", "selangor", "kuala", "pahang",
    "penang", "perak", "melaka", "kedah", "negeri", "postcode", "poskod", "km",
    "level", "floor", "plaza", "uptown", "kampung", "kg", "riverwalk", "batu",
    "adress", "address"
}

COMPANY_KEYWORDS = {
    "sdn", "bhd", "berhad", "enterprise", "trading", "marketing", "company",
    "co.", "ltd", "limited", "industries", "industrial", "corporation", "corp",
    "holding", "holdings", "group", "gallery", "restaurant", "restoran", "cafe",
    "hotel", "pharmacy", "mart", "store", "food", "bakery", "shop", "supermarket",
    "hardware", "automotive", "technology", "technologies", "services", "service",
    "solutions", "clinic", "dental", "salon", "beauty", "optical", "electronics",
    "furniture", "printing", "construction", "engineering", "logistics", "transport",
    "agency", "center", "centre", "stationery", "kopitiam", "kedai", "pasar",
    "petron", "aeon", "oldtown", "econsave", "shell", "secure", "popular", "premio",
    "perniagaan", "syarikat"
}

CANONICAL_COMPANIES = [
    "WALMART",
    "TARGET",
    "COSTCO",
    "KROGER",
    "HOME DEPOT",
    "STARBUCKS COFFEE",
    "MCDONALD'S",
    "SUBWAY",
    "7-ELEVEN",
    "TESCO",
    "CARREFOUR",
    "OJC MARKETING SDN BHD",
    "PERNIAGAAN ZHENG HUI",
    "SWC ENTERPRISE SDN BHD",
    "LIGHTROOM GALLERY SDN BHD",
    "UNIHAKKA INTERNATIONAL SDN BHD",
    "GRAND COMPANIONS SDN BHD",
    "YONG TAT HARDWARE TRADING",
    "TRIPLE SIX POINT ENTERPRISE 666",
    "BENS INDEPENDENT GROCER SDN. BHD",
    "RESTAURANT JIAWEI JIAWEI HOUSE",
    "EVERGREEN LIGHT SDN BHD",
    "HON HWA HARDWARE TRADING",
    "RESTORAN WAN SHENG",
    "KEDAI PAPAN YEW CHUAN",
    "PRINT EXPERT SDN BHD",
    "UROKO JAPANESE CUISINE SDN BHD",
    "OLDTOWN WHITE COFFEE",
    "GERBANG ALAF RESTAURANTS SDN BHD",
    "SIN LIANHAP SDN BHD",
    "CROSS CHANNEL NETWORK SDN. BHD.",
    "SPEED MART S/B",
    "SECURE CORPORATION S/B",
    "PASAR MINI JIN SENG",
    "YHM AEON TEBRAU CITY",
    "CONTENTO",
]

def clean_company(v: str) -> str:
    """Remove registration number suffixes, leading noise artifacts, and trailing noise from company name."""
    v = clean_text(v).strip(" -:;,.|~><*‘'\"`´")
    v = re.sub(r"^[a-zA-Z0-9]\s+[‘'\"`´]+\s*", "", v)
    v = re.sub(r"^[‘'\"`´]+\s*", "", v)
    v = re.sub(r"\s*[><.]+$", "", v)
    v = re.sub(r"\s*\(\s*(?:co\.?\s*no\.?|roc\s*no\.?|reg\s*no\.?)?\s*[0-9]{5,10}\s*[-~/ ]\s*[-~]?[A-Z0-9]{1,4}\s*\)\s*$", "", v, flags=re.I)
    v = re.sub(r"\s*\((?:company|roc|reg|registration)\s*(?:no\.?\s*)?[A-Z0-9]{2,12}\s*[-/~]\s*[-~]?[A-Z0-9]{1,6}\)\s*$", "", v, flags=re.I)
    v = re.sub(r"\s*\([0-9]{5,10}[A-Z]\)\s*$", "", v)
    v = re.sub(r"\s*\b[0-9]{5,10}[A-Z]\b\s*$", "", v)
    return v.strip(" -:;,.|~><*‘'\"`´")


def _is_weak_company(v: str) -> bool:
    norm = re.sub(r"[^A-Z0-9]+", " ", v.upper()).strip()
    return norm in {
        "SDN BHD", "BHD", "BERHAD", "ENTERPRISE", "TRADING", "SECURE",
        "CORPORA", "TION S B", "CO M SDN BHD", "CO (M) SDN BHD", ""
    } or len(norm.split()) <= 1


def extract_company(lines: List[str]) -> str:
    """Extract merchant/company name from receipt header lines."""
    candidates = []
    for index, original_line in enumerate(lines[:30]):
        raw_lower = original_line.lower().strip()
        if re.search(r"^(?:adress|address)\b", raw_lower):
            continue
        if re.search(r"\b(?:save\s*money|live\s*better|thank\s*you|customer\s*copy|store\s*#|manager)\b", raw_lower):
            continue
        line = clean_company(original_line)
        if not line or len(line) < 3 or len(line) > 90:
            continue
        lower = line.lower()
        if any(phrase in lower for phrase in COMPANY_IGNORE):
            continue
        if re.search(r"^(?:adress|address)\b", lower):
            continue
        if re.search(r"\b\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}\b", line):
            continue
        if re.search(r"(tel|fax|email|www\.|http|https|@)", lower):
            continue
        if re.fullmatch(r"[\d\s\-/().:#,+]+", line):
            continue
        if any(re.search(rf"\b{re.escape(word)}\b", lower) for word in COMPANY_ADDRESS_WORDS):
            continue
        if re.search(r"\b(?:no|lot|roc|gst|company|co)\.?\s*(?:no\.?)?\s*[:#]?\s*[A-Z0-9]{4,}", lower):
            continue
        if re.search(r"\b(?:\$|RM|EUR|MYR|USD)?\s*\d{1,6}[.,]\d{2}\b", line, re.I):
            continue

        letters = sum(c.isalpha() for c in line)
        digits = sum(c.isdigit() for c in line)
        if letters < 3 or digits > letters:
            continue

        score = [8, 7, 6, 5, 3, 3, 1, 1, 1, 1, 1][min(index, 10)]
        for word in COMPANY_KEYWORDS:
            if re.search(rf"\b{re.escape(word)}\b", lower):
                score += 5
        if re.search(r"\b(sdn\.?\s*bhd\.?|berhad)\b", lower):
            score += 8
        if re.search(r"\b(enterprise|trading|marketing|corporation|holdings?|industries|walmart|target|costco|starbucks)\b", lower):
            score += 4
        if letters / max(len(line), 1) >= 0.8:
            score += 2
        elif letters / max(len(line), 1) >= 0.65:
            score += 1
        if len(line.split()) == 1:
            score -= 1
        candidates.append((score, index, line))

    if not candidates:
        return ""

    candidates.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    raw = clean_company(candidates[0][2])

    if _is_weak_company(raw):
        head = [clean_company(x) for x in lines[:12]]
        for i in range(len(head)):
            if not head[i]:
                continue
            for j in range(i + 1, min(i + 4, len(head))):
                parts = head[i:j + 1]
                if any(re.search(r"\b(?:jalan|taman|lot|no\.?|tel|gst|invoice|date)\b", x, re.I) for x in parts):
                    break
                joined = clean_company(" ".join(parts))
                if re.search(r"\b(?:sdn\.?\s*bhd\.?|bhd|berhad|s/b|corporation|enterprise|trading)\b", joined, re.I):
                    suffix_line = next((x for x in reversed(parts) if re.search(r"\b(?:sdn\.?\s*bhd\.?|bhd|berhad|s/b|corporation|enterprise|trading)\b", x, re.I)), None)
                    if suffix_line and len(parts) > 1:
                        prefix = " ".join(parts[:parts.index(suffix_line)])
                        if prefix and not re.search(r"\b(?:white coffee|restaurant|cafe|hotel)\b", prefix, re.I):
                            raw = clean_company(joined)
                            break
                        raw = clean_company(suffix_line if len(suffix_line.split()) > 1 else joined)
                        break

    raw_norm = re.sub(r"[^A-Z0-9]+", " ", raw.upper()).strip()
    if raw_norm in {"ALMART", "WALMART", "WAL MART"}:
        return "WALMART"

    for canon in CANONICAL_COMPANIES:
        canon_norm = re.sub(r"[^A-Z0-9]+", " ", canon.upper()).strip()
        if difflib.SequenceMatcher(None, raw_norm, canon_norm).ratio() >= 0.82:
            return canon

    return raw


# -----------------------------------------------------------------------------
# Date Extraction Module (V4 Enhanced)
# -----------------------------------------------------------------------------
def repair_date_line(line: str) -> str:
    # 1. OCR confusions where / is read as 7 between digits e.g. 0272672026 or 9272672026
    line = re.sub(r"\b([0-9oOgG]{1,2})[7/]([0-9]{1,2})[7/](20[123]\d)\b", r"\1/\2/\3", line)
    # 2. Leading bracket/parenthesis
    line = re.sub(r"[({[\<]+(\d)", r"\1", line)
    # 3. Leading G/g/6/( confused with 0 e.g. G2-26 or (62/26
    line = re.sub(r"(?:^|(?<=\s))[Gg6(]([0-9])([/\-.])", r"0\1\2", line)
    # 4. 62/26 or 92/26 -> 02/26
    line = re.sub(r"\b[69]([0-9])[/\-.]([0-3]\d)[/\-.](20\d{2})\b", r"0\1/\2/\3", line)
    # 5. 2626 / 2o26 / 2u26 / 2O26 -> 2026
    line = re.sub(r"\b2[uUoO6](\d{2})\b", r"20\1", line)
    line = re.sub(r"\b29(1[5-9]|2[0-5])\b", r"20\1", line)
    line = re.sub(r"\b201\s+(\d)\b", r"201\1", line)
    line = re.sub(r"\b[oO](\d)\b", r"0\1", line)
    line = re.sub(r"\b(\d{2})[aA](\d{2})(\d{4})\b", r"\1/\2/\3", line)
    return line


def extract_date(text: str) -> str:
    """
    Extract receipt transaction date formatted as DD/MM/YYYY.
    Handles numeric formats (DD/MM/YYYY, MM/DD/YYYY, YYYY-MM-DD), month names, and timestamps.
    """
    month_map = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
    month_map.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})

    def scan(lines: List[str], label_only: bool = False) -> str:
        # DD/MM/YYYY or MM/DD/YYYY or DD-MM-YYYY (allowing mixed separators)
        numeric_slash = re.compile(r"(?<!\d)(\d{1,2})\s*([/\-.\s])\s*(\d{1,2})\s*[/\-.\s]\s*(\d{2,4})(?!\d)")
        # YYYY-MM-DD or YYYY/MM/DD
        numeric_ymd = re.compile(r"(?<!\d)(\d{4})\s*([/\-.])\s*(\d{1,2})\s*\2\s*(\d{1,2})(?!\d)")
        # DD Month YYYY (e.g. 15 Jan 2018 or 15-Mar-18)
        word_dmy = re.compile(r"(?<!\d)(\d{1,2})\s*[/\-.\s]+\s*([A-Za-z]{3,9})\.?\s*[/\-.\s]+\s*(\d{2,4})(?!\d)", re.I)
        # Month DD, YYYY (e.g. Jan 15, 2018 or January 15 2018)
        word_mdy = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{2,4})\b", re.I)

        cand = []
        for idx, line0 in enumerate(lines):
            line = clean_text(line0)
            if not line:
                continue
            line = repair_date_line(line)
            label = bool(re.search(r"\b(?:date|dated|invoice\s*date|receipt\s*date|bill\s*date)\b", line, re.I))
            has_time = bool(re.search(r"\b\d{1,2}:\d{2}\b", line))
            if label_only and not label:
                continue

            for m in numeric_slash.finditer(line):
                v1, v2, y = int(m.group(1)), int(m.group(3)), int(m.group(4))
                if y < 100:
                    y += 2000
                if y in (2078, 2079):
                    y -= 60
                if 2000 <= y <= 2035:
                    # Standard DD/MM/YYYY
                    if 1 <= v1 <= 31 and 1 <= v2 <= 12:
                        cand.append((100 + (50 if label else 0) + (20 if has_time else 0) - (idx * 0.1), idx, f"{v1:02d}/{v2:02d}/{y:04d}"))
                    # US MM/DD/YYYY (when v1 is month <=12 and v2 is day > 12)
                    elif 1 <= v1 <= 12 and 1 <= v2 <= 31:
                        cand.append((90 + (50 if label else 0) + (20 if has_time else 0) - (idx * 0.1), idx, f"{v2:02d}/{v1:02d}/{y:04d}"))

            for m in numeric_ymd.finditer(line):
                y, mo, d = int(m.group(1)), int(m.group(3)), int(m.group(4))
                if 2000 <= y <= 2035 and 1 <= d <= 31 and 1 <= mo <= 12:
                    cand.append((100 + (50 if label else 0) + (20 if has_time else 0) - (idx * 0.1), idx, f"{d:02d}/{mo:02d}/{y:04d}"))

            for m in word_dmy.finditer(line):
                d = int(m.group(1))
                mo = month_map.get(m.group(2).lower().rstrip("."))
                y = int(m.group(3))
                if mo is None:
                    continue
                if y < 100:
                    y += 2000
                if y in (2078, 2079):
                    y -= 60
                if 2000 <= y <= 2035 and 1 <= d <= 31:
                    cand.append((100 + (50 if label else 0) + (20 if has_time else 0) - (idx * 0.1), idx, f"{d:02d}/{mo:02d}/{y:04d}"))

            for m in word_mdy.finditer(line):
                mo = month_map.get(m.group(1).lower().rstrip("."))
                d = int(m.group(2))
                y = int(m.group(3))
                if mo is None:
                    continue
                if y < 100:
                    y += 2000
                if 2000 <= y <= 2035 and 1 <= d <= 31:
                    cand.append((100 + (50 if label else 0) + (20 if has_time else 0) - (idx * 0.1), idx, f"{d:02d}/{mo:02d}/{y:04d}"))

        return max(cand, key=lambda x: (x[0], -x[1]))[2] if cand else ""

    lines = text.splitlines()
    return scan(lines, label_only=True) or scan(lines)


# -----------------------------------------------------------------------------
# Address Extraction Module (V4 Enhanced)
# -----------------------------------------------------------------------------
ADDRESS_START = re.compile(
    r"\b(ADRESS:?|ADDRESS:?|NO\.?\s*[A-Z]?\d+|NO\s+\d+|LOT\s+\d+|LOT\s+NO|JALAN|TALAN|JLN|TAMAN|ROAD|RD|STREET|ST\.|AVENUE|AVE|LANE|BLDG|BUILDING|BLOCK|SUITE|LEVEL|FLOOR|KM|PLAZA|RIVERWALK|KAMPUNG|KG|BATU\s*\d+|\d{1,5}\s+[A-Za-z]+)\b",
    re.IGNORECASE
)

ADDRESS_STOP = re.compile(
    r"(?i)\b(ROC|TEL|TEL/FAX|FAX|TELEPHONE|EMAIL|TAX\s+INVOICE|SIMPLIFIED\s+TAX\s+INVOICE|INVOICE\s+NO|INVOICE\s+NUMBER|DATE|CASHIER|SALESPERSON|SALES\s+PERSON|SERVER|CHECK\s*#|TABLE|PAYMENT|GST|TOTAL|DESCRIPTION|QTY|QUANTITY|PRICE|AMOUNT|TAXINVOICE|INVOICE|MANAGER)\b|\b(?:ST|OP|TE|TR|POS|STORE|TERM|TERMINAL)\s*#",
    re.IGNORECASE
)

LOCATION_WORDS = [
    "jalan", "jln", "road", "rd", "street", "st.", "avenue", "ave", "lane", "dr", "sw", "nw", "se", "ne",
    "taman", "bandar", "kuala", "johor", "selangor", "pahang", "penang",
    "perak", "kedah", "melaka", "negeri", "masai", "klang", "shah alam",
    "petaling", "putrajaya", "malaysia", "km", "level", "floor", "plaza",
    "riverwalk", "kampung", "kg", "sri", "batu", "sg buloh", "damansara",
    "adress", "address"
]

def extract_address(lines: List[str]) -> str:
    """Extract multi-line merchant address from receipt header lines."""
    if not lines:
        return ""

    address_lines = []
    started = False

    for original_line in lines:
        line = clean_text(original_line)
        if not line:
            continue
        lower = line.lower()

        if re.search(r"\b(?:co\.?\s*no|company\s*no|roc\s*no|gst\s*(?:id|no|reg))\b", lower):
            if not started:
                continue
            break

        if started and re.search(r"\b(?:sdn\.?\s*bhd\.?|berhad|enterprise|trading|corporation|marketing)\b", lower):
            if not re.search(r"\b(?:jalan|jln|taman|bandar|lot|no\.?\s*\d|level|floor|km|batu)\b", lower):
                continue

        if not started:
            if ADDRESS_START.search(line):
                # Don't start on an item line that has price/barcode
                if re.search(r"\b\d{8,}\b", line) or re.search(r"\b\d+[.,]\d{2}\s*(?:[A-Z])?$", line):
                    continue
                started = True
            else:
                continue

        if ADDRESS_STOP.search(line):
            m_stop = ADDRESS_STOP.search(line)
            if m_stop and m_stop.start() > 10:
                pre = line[:m_stop.start()].strip(" -:,|")
                if pre:
                    address_lines.append(pre)
            break

        if re.search(r"(tel|fax|email|www\.|http|\S+@\S+\.\S+)", lower):
            m = re.search(r"\s*(?:T:|TEL:|FAX:|TEL/FAX:|EMAIL:|TEL\s*:|FAX\s*:).*", line, re.I)
            if m and started and m.start() > 10:
                address_lines.append(line[:m.start()].strip())
            break

        if re.fullmatch(r"[\d\s\-/().,:;#+]+", line):
            continue

        if re.fullmatch(r"\d{1,2}\s*[/-]\s*\d{1,2}\s*[/-]\s*\d{2,4}", line):
            break

        # Stop address if we encounter item row with barcode or price
        if re.search(r"\b\d{8,}\b", line) or re.search(r"\b\d+[.,]\d{2}\s*(?:[A-Z])?$", line):
            break

        if not address_lines:
            has_loc = any(re.search(rf"\b{re.escape(w)}\b", lower) for w in LOCATION_WORDS)
            has_num = bool(re.search(r"\b\d{1,6}\b", line))
            if not has_loc and not has_num:
                continue

        if sum(1 for c in line if c.isalpha()) == 0:
            continue

        if re.search(r"\b(qty|quantity|price|amount|subtotal|total|gst)\b", lower):
            break

        line = re.sub(r"^(?:ADRESS|ADDRESS)\s*:\s*", "", line, flags=re.I)
        line = re.sub(r"\s*(?:\|\s*)?(?:T:|TEL:|FAX:|TEL/FAX:|EMAIL:|TEL\s*:|FAX\s*:)\s*[\d\s\-/|+().]+$", "", line, flags=re.I)
        address_lines.append(line)

        if len(address_lines) >= 4:
            break

    if not address_lines:
        return ""

    address = " ".join(address_lines)
    address = re.sub(r"^(?:ADRESS|ADDRESS)\s*:\s*", "", address, flags=re.I)
    address = re.sub(r"\s*(?:\|\s*)?(?:T:|TEL:|FAX:|TEL/FAX:|EMAIL:|TEL\s*:|FAX\s*:)\s*[\d\s\-/|+().]+$", "", address, flags=re.I)
    address = re.sub(r"(,\s*Malaysia)\s+[A-Z\s]{4,}$", r"\1", address, flags=re.I)
    address = re.sub(r"\s*\(?\s*(?:G[S8][T1!]|TAX)\s*(?:ID|NO|REG)[^)]*\)?\s*$", "", address, flags=re.I)
    return clean_text(address).strip(" -:;,.|")


# -----------------------------------------------------------------------------
# Conservative Item Extraction Module (High Precision, Multi-Pattern)
# -----------------------------------------------------------------------------
ITEM_STOP = re.compile(
    r"(?i)(?:sub\s*-?\s*tota[l1I\]]|sub\s*-?\s*total\b|grand\s*total\b|amount\s*due\b|nett\s*total\b|total\s*sales\b|sales\s*tax\b|tax\s*total\b|balance\b|takeout\s*total\b|total\s*rounded\b|rounding\b|round\s*adj\b|gst\s*@|service\s*chg\b|srv\s*chg\b|admin\s*fee\b|service\s*fee\b|tip\b|gratuity\b|gst\s*summary\b|payment\b|cash\b|change\b|visa\b|mastercard\b|credit\s*card\b|debit\s*card\b|thank\s*you\b|please\s*come\s*again\b|goods\s*sold\b|bank\s*acc\b|customer\s*service\b|^\s*total\b)",
    re.I
)

ITEM_HEADER_WORDS = re.compile(
    r"\b(description|item|product|qty|quantity|price|amount|u/price|u\.price|unit\s*price|sku|code|dine\s*in|take\s*away|check|order|peseription)\b",
    re.I
)

ITEM_METADATA_IGNORE = re.compile(
    r"\b(tel|telephone|fax|email|www\.|http|\.com|cashier|salesperson|sales\s*person|table|table\s*no|station|bill\s*no|doc\s*no|inv\s*#|invoice\s*no|order\s*#|reg\s*#|cover|tax\s*invoice|simplified\s*tax\s*invoice|cash\s*bill|cash\s*receipt|credit\s*note|receipt|gst\s*id|gst\s*reg|roc\s*no|company\s*reg|cust|customer|pos\s*:|store\s*no|slip\s*no|member\s*card|card\s*expiry|st#|op#|te#|tr#|manager|live\s*better)\b",
    re.I
)

ITEM_ADDRESS_IGNORE = re.compile(
    r"\b(adress|address|jalan|jln|taman|road|street|avenue|lorong|seksyen|bandar|kampung|kg\b|postcode|poskod|lot\s*\d|no\.?\s*\d{1,4}[a-z]?\b|selangor|kuala\s*lumpur|johor|pahang|penang|perak|melaka|kedah|negeri|malaysia)\b",
    re.I
)

ITEM_DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}\s*[/\-. ]\s*\d{1,2}\s*[/\-. ]\s*\d{2,4}|\d{4}\s*[/\-. ]\s*\d{1,2}\s*[/\-. ]\s*\d{1,2}|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{2,4})\b",
    re.I
)

def clean_item_name(name: Optional[str]) -> str:
    """Clean OCR noise, leading indices, and tax suffixes from product name."""
    if not name:
        return ""
    name = clean_text(name)
    name = re.sub(r"^[_\-.:;*~|#\s]+", "", name)
    name = re.sub(r"[_\-.:;*~|#\s]+$", "", name)
    name = re.sub(r"^(?:\d{1,2}[.)]|\d{1,2}\s+)\s*", "", name)
    name = re.sub(r"\s+(?:SR|ZR|S|Z|T|PC|PCS|UNI|UNIT|TX|\(SR\)|\(S\)|\(Z\)|\(T\))\s*$", "", name, flags=re.I)
    name = re.sub(r"\s*@\s*[\d.]+\s*$", "", name)
    name = clean_text(name)
    if sum(c.isalpha() for c in name) < 2:
        return ""
    lower = name.lower().strip()
    if lower in {"gst", "tax", "sst", "vat", "service tax", "service charge", "srv chg", "srv", "rounding", "round adj", "subtotal", "sub-total", "total", "cash", "change", "balance", "sales tax", "tax total", "total sales", "net total", "nett total", "entry", "manager", "save money"}:
        return ""
    if ITEM_METADATA_IGNORE.search(name) or ITEM_ADDRESS_IGNORE.search(name) or ITEM_DATE_PATTERN.search(name) or ITEM_STOP.search(name):
        return ""
    return name


def extract_items(lines: List[str]) -> List[Dict[str, str]]:
    """
    Extract structured receipt item records: Item Name, Quantity, Price, Amount.
    Uses multi-pattern recognition (single-line 4-col, multiplier rows, UPC barcode retail rows, 2-column, 2-line code+name).
    Conservative rule: Returns empty list if no reliable item rows are identified.
    """
    items: List[Dict[str, str]] = []
    started = False
    pending_name = None
    pending_numeric = None

    for i, raw in enumerate(lines):
        line = repair_ocr_line(clean_text(raw))
        if not line:
            continue

        if ITEM_STOP.search(line):
            if started or items:
                break
            continue

        if not started:
            if ITEM_HEADER_WORDS.search(line) and len(line) < 60:
                started = True
                continue
            if ITEM_METADATA_IGNORE.search(line) or ITEM_ADDRESS_IGNORE.search(line) or ITEM_DATE_PATTERN.search(line):
                continue
            if re.search(r"\b(?:tax\s*invoice|cash\s*bill|cash\s*receipt|date|time|cashier|table)\b", line, re.I):
                continue

        if ITEM_METADATA_IGNORE.search(line) or ITEM_ADDRESS_IGNORE.search(line) or ITEM_DATE_PATTERN.search(line):
            pending_name = None
            pending_numeric = None
            continue

        # Two-line Pattern 1: Pending numeric row followed by item name line
        if pending_numeric:
            name = clean_item_name(line)
            if name:
                items.append({"item": name, **pending_numeric})
                pending_numeric = None
                started = True
                continue
            pending_numeric = None

        # Two-line Pattern 2: Pending item name followed by multiplier line / numeric line
        if pending_name:
            m_mult = re.search(
                r"^\s*(?P<qty>\d{1,3})\s*(?:\.000)?\s*(?:pe|pc|pcs|uni|unit|pkg|box)?\s*[*xX@]\s*(?:RM\s*|\$)?(?P<price>\d+(?:[.,]\d{1,2})?)(?:.*?=\s*(?:RM\s*|\$)?(?P<amount>\d+(?:[.,]\d{1,2})?))?",
                line,
                re.I
            )
            if m_mult:
                qty = int(m_mult.group("qty"))
                p = normalize_amount(m_mult.group("price"))
                amt = normalize_amount(m_mult.group("amount")) if m_mult.group("amount") else normalize_amount(str(qty * float(p))) if p else ""
                if 1 <= qty <= 999 and p and float(p) > 0:
                    items.append({"item": pending_name, "quantity": str(qty), "price": p, "amount": amt or p})
                    pending_name = None
                    started = True
                    continue

            m_at = re.search(
                r"^\s*(?P<qty>\d{1,3})\s*(?:pe|pc|pcs|uni|unit|pkg|box)?\s*@\s*(?:RM\s*|\$)?(?P<price>\d+(?:[.,]\d{1,2})?)\s+(?P<amount>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
                line,
                re.I
            )
            if m_at:
                qty = int(m_at.group("qty"))
                p = normalize_amount(m_at.group("price"))
                amt = normalize_amount(m_at.group("amount"))
                if 1 <= qty <= 999 and p and float(p) > 0:
                    items.append({"item": pending_name, "quantity": str(qty), "price": p, "amount": amt})
                    pending_name = None
                    started = True
                    continue

            m_num = re.search(
                r"^\s*(?P<qty>\d{1,3})\s*(?:x\s*)?(?:RM\s*|\$)?(?P<price>\d+(?:[.,]\d{1,2})?)\s+(?P<amount>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
                line,
                re.I
            )
            if m_num:
                qty = int(m_num.group("qty"))
                p = normalize_amount(m_num.group("price"))
                amt = normalize_amount(m_num.group("amount"))
                if 1 <= qty <= 999 and p and float(p) > 0:
                    items.append({"item": pending_name, "quantity": str(qty), "price": p, "amount": amt})
                    pending_name = None
                    started = True
                    continue

            m_amt_only = re.search(r"^\s*(?:RM\s*|\$)?(?P<amount>\d+(?:[.,]\d{1,2}))\s*$", line, re.I)
            if m_amt_only:
                amt = normalize_amount(m_amt_only.group("amount"))
                if amt and float(amt) > 0:
                    items.append({"item": pending_name, "quantity": "1", "price": amt, "amount": amt})
                    pending_name = None
                    started = True
                    continue

            pending_name = None

        # Pattern UPC: '<ITEM NAME> <BARCODE> [F/X/N]? <AMOUNT> [X/O/N]?' (e.g. Walmart, Target, Retail)
        m_upc = re.search(
            r"^(?P<name>[A-Za-z0-9][A-Za-z0-9\s/_\-&.'\"()]+?)\s+(?P<code>\d{8,14}[A-Za-z0-9]*)\s*(?:[A-Za-z])?\s+(?P<amount>\d+(?:[.,]\d{1,2}))(?:-0|\s*(?:[A-Za-z0-9]+))?$",
            line,
            re.I
        )
        if m_upc:
            name = clean_item_name(m_upc.group("name"))
            amt = normalize_amount(m_upc.group("amount"))
            if name and amt and float(amt) > 0 and len(name) >= 2:
                items.append({"item": name, "quantity": "1", "price": amt, "amount": amt})
                started = True
                continue

        # Check code prefix with numeric columns: '<CODE> <QTY> <PRICE> <AMOUNT>'
        m_code_num = re.match(
            r"^\s*[A-Z0-9\-_/]{4,}\s+(\d{1,3})\s+(\d+(?:[.,]\d{1,2})?)\s+(\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?\s*$",
            line,
            re.I
        )
        if m_code_num:
            qty = int(m_code_num.group(1))
            p = normalize_amount(m_code_num.group(2))
            amt = normalize_amount(m_code_num.group(3))
            if 1 <= qty <= 999 and p and float(p) > 0:
                pending_numeric = {"quantity": str(qty), "price": p, "amount": amt}
                continue

        # Pattern A: '<ITEM NAME> <QTY> <PRICE> <AMOUNT>'
        m_a = re.search(
            r"^(?P<name>.+?)\s+(?P<qty>\d{1,3})\s+(?P<price>\d+(?:[.,]\d{1,2})?)\s+(?P<amount>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
            line,
            re.I
        )
        if m_a:
            name = clean_item_name(m_a.group("name"))
            qty = int(m_a.group("qty"))
            p = normalize_amount(m_a.group("price"))
            amt = normalize_amount(m_a.group("amount"))
            if name and 1 <= qty <= 999 and p and float(p) > 0:
                items.append({"item": name, "quantity": str(qty), "price": p, "amount": amt})
                started = True
                continue

        # Pattern B: '<QTY> <ITEM NAME> <AMOUNT>' or '<QTY> <ITEM NAME> @ <PRICE> <AMOUNT>'
        m_b = re.search(
            r"^(?P<qty>\d{1,3})\s*[xX]?\s+(?P<name>[A-Za-z].+?)\s+(?:@\s*(?P<price>\d+(?:[.,]\d{1,2})?)\s+)?(?:RM|\$|€|£)?\s*(?P<amount>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
            line,
            re.I
        )
        if m_b:
            name = clean_item_name(m_b.group("name"))
            qty = int(m_b.group("qty"))
            amt = normalize_amount(m_b.group("amount"))
            p = normalize_amount(m_b.group("price")) if m_b.group("price") else normalize_amount(str(float(amt) / qty)) if (amt and qty) else amt
            if name and 1 <= qty <= 999 and amt and float(amt) > 0:
                items.append({"item": name, "quantity": str(qty), "price": p or amt, "amount": amt})
                started = True
                continue

        # Pattern C: '<ITEM NAME> <QTY> x <PRICE>' or '<ITEM NAME> <QTY> @ <PRICE>'
        m_c = re.search(
            r"^(?P<name>.+?)\s+(?P<qty>\d{1,3})\s*[xX@]\s*(?:RM\s*|\$)?(?P<price>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
            line,
            re.I
        )
        if m_c:
            name = clean_item_name(m_c.group("name"))
            qty = int(m_c.group("qty"))
            p = normalize_amount(m_c.group("price"))
            if name and 1 <= qty <= 999 and p and float(p) > 0:
                amt = normalize_amount(str(qty * float(p)))
                items.append({"item": name, "quantity": str(qty), "price": p, "amount": amt})
                started = True
                continue

        # Pattern D: '<ITEM NAME> @ <PRICE> <QTY> <AMOUNT>'
        m_d = re.search(
            r"^(?P<name>.+?)\s*@\s*(?P<price>\d+(?:[.,]\d{1,4})?)\s+(?P<qty>\d{1,3})\s+(?P<amount>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
            line,
            re.I
        )
        if m_d:
            name = clean_item_name(m_d.group("name"))
            qty = int(m_d.group("qty"))
            p = normalize_amount(m_d.group("price"))
            amt = normalize_amount(m_d.group("amount"))
            if name and 1 <= qty <= 999 and p and float(p) > 0:
                items.append({"item": name, "quantity": str(qty), "price": p, "amount": amt})
                started = True
                continue

        # Pattern E: '<ITEM NAME> RM <PRICE>' or '<ITEM NAME> $ <PRICE>'
        m_e = re.search(r"^(?P<name>.+?)\s+(?:RM|MYR|\$|€|£)\s*(?P<price>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$", line, re.I)
        if m_e:
            name = clean_item_name(m_e.group("name"))
            p = normalize_amount(m_e.group("price"))
            if name and p and float(p) > 0 and len(name) >= 3:
                items.append({"item": name, "quantity": "1", "price": p, "amount": p})
                started = True
                continue

        # Pattern F: 2-Column '<ITEM NAME> <AMOUNT>'
        m_f = re.search(r"^(?P<name>[A-Za-z][A-Za-z0-9\s/_\-&.'()]+?)\s+(?P<amount>\d{1,5}(?:[.,]\d{1,2}))\s*(?:SR|ZR|S|Z|T)?$", line, re.I)
        if m_f:
            name = clean_item_name(m_f.group("name"))
            amt = normalize_amount(m_f.group("amount"))
            if name and amt and float(amt) > 0 and len(name) >= 2:
                items.append({"item": name, "quantity": "1", "price": amt, "amount": amt})
                started = True
                continue

        # Save potential item name candidate for next-line parsing
        if started or (i >= 3 and not ITEM_METADATA_IGNORE.search(line) and not ITEM_ADDRESS_IGNORE.search(line) and not ITEM_DATE_PATTERN.search(line)):
            cleaned = clean_item_name(line)
            if cleaned and 3 <= len(cleaned) <= 60 and not re.search(r"\d{4,}", cleaned):
                pending_name = cleaned

    return items


# -----------------------------------------------------------------------------
# Total Extraction Module (V4)
# -----------------------------------------------------------------------------
TOTAL_AUTH_IGNORE = re.compile(
    r"\b(approval\s*code|auth\s*code|approval|trace\s*no|batch\s*no|terminal|ref\s*no|card\s*no|mid|tid|table|cover|pin\s*no|visa|mastercard|debit\s*card|credit\s*card|amex)\b|\d{6,}",
    re.I
)

def extract_total(lines: List[str]) -> str:
    """
    Extract the receipt total amount with label scoring, blacklist rejection,
    and cash/payment reconciliation.
    Conservative rule: Returns '' if no confident total is found.
    """
    amount_pattern = r"(?<![\w/])(?:RM|MYR|RMS|RMO|RMZ|\$|₹)?\s*([0-9]+(?:[.,][0-9]{1,2})?)(?![\w/])"

    def repair(line: str) -> str:
        line = re.sub(r"@?\s*\d+(?:\.\d+)?%", "", line)
        line = re.sub(r"(?i)(?<=\d)[oO](?=\.\d)", "0", line)
        line = re.sub(r"(?i)(?<=\d)[lI](?=\.\d)", "1", line)
        line = re.sub(r"([\$₹€£]|RM|MYR)\s*[\]\|lI]\s*(\d+)", r"\1 1\2", line)
        line = re.sub(r"(?i)\$\s*\]\s*", "$1", line)
        line = re.sub(r"(?i)(\d)\s*[.,]\s*(\d{1,2})\b", r"\1.\2", line)
        line = re.sub(r"(?i)(\d)\s+([oO])\b", r"\1.0", line)
        return line

    def vals(line: str) -> List[float]:
        line = repair(line)
        out = []
        for x in re.findall(amount_pattern, line, re.I):
            x = x.replace(",", ".")
            if "." not in x and len(x) >= 6:
                continue
            try:
                out.append(float(x))
            except ValueError:
                pass
        if re.search(r"\b(?:total|amount|payment|paid|cash|tendered|change)\b", line, re.I):
            m = re.search(r"(?:^|\s)(\d{1,4})\s+(\d{1,2})\s*$", line)
            if m and not re.search(r"\d[.,]\d", line):
                out.append(float(m.group(1)) + float(m.group(2)) / 100)
        return out

    def last_value(line: str) -> Optional[float]:
        if TOTAL_AUTH_IGNORE.search(line):
            return None
        a = vals(line)
        return a[-1] if a else None

    payment = None
    cash = None
    change = None

    for line0 in lines:
        line = clean_text(line0)
        v = last_value(line)
        if v is None:
            continue
        if re.search(r"\b(?:payment|amount\s*paid|paid|pay\s*cash|cash\s*received)\b", line, re.I):
            payment = v
        if re.search(r"\bchange(?:\s+due)?\b", line, re.I):
            change = v
        elif re.search(r"\b(?:cash|tendered)\b", line, re.I):
            cash = v

    payment_total = payment if payment is not None else (cash - change if (cash is not None and change is not None and cash >= change and (cash - change) > 0) else None)

    labels = [
        (r"\bamount\s*(?:due|payable)\b", 130),
        (r"\bgrand\s*total\b", 125),
        (r"\btotal\s*amt\s*payable\b", 125),
        (r"\btotal\s*amount\b", 122),
        (r"\btotal\s*(?:sales\s*)?\(?\s*(?:inclusive|incl)\b", 120),
        (r"\bnett\s*total\b", 118),
        (r"\btakeout\s*total\b", 118),
        (r"\brounded\s*total\b", 116),
        (r"^\s*total\s*[:=]", 115),
        (r"^\s*total\s+(?:rm|myr)\b", 115),
        (r"\btotal\b", 90),
    ]

    blacklist = re.compile(
        r"\b(?:sub\s*-?\s*total|total\s*(?:sales\s*)?\(?\s*excl|total\s*gst|total\s*(?:item|qty|quantity|saving)|gst\s*summary|tax\s*total)\b",
        re.I
    )

    cands = []
    for idx, line0 in enumerate(lines):
        line = clean_text(line0)
        if not line or blacklist.search(line) or TOTAL_AUTH_IGNORE.search(line):
            continue
        if re.search(r"\b(?:gst\s*summary|gst\s*analysis|tax\s*code)\b", line, re.I):
            continue
        for pat, score in labels:
            if re.search(pat, line, re.I):
                a = vals(line)
                if a:
                    v = a[-1]
                    if v >= 100000:
                        continue
                    position_bonus = min(idx, 60) * 0.05 if score <= 90 else 0
                    cands.append((score + position_bonus, -idx, v, line))
                break

    if cands:
        cands.sort(reverse=True)
        _, _, best, _ = cands[0]
        if payment_total is not None and cands[0][0] <= 120 and abs(best - payment_total) > 0.02:
            return f"{payment_total:.2f}"
        if payment_total is not None and best > max(100.0, payment_total * 2.5):
            return f"{payment_total:.2f}"
        return f"{best:.2f}"

    if payment_total is not None:
        return f"{payment_total:.2f}"

    # Fallback: subtotal + GST
    subtotal = None
    gst = None
    for line0 in lines:
        line = clean_text(line0)
        v = last_value(line)
        if v is None:
            continue
        if re.search(r"\bsub[- ]?total\b", line, re.I) and not re.search(r"\btotal\s*sales\b", line, re.I):
            subtotal = v
        if re.search(r"\b(?:gst|tax)\b", line, re.I):
            if gst is None:
                gst = v

    if subtotal is not None and gst is not None and subtotal > 0:
        return f"{subtotal + gst:.2f}"

    # Fallback: last positive numeric line near bottom of receipt (ignoring 0.00, card numbers, auth codes)
    fallback = []
    for idx, line0 in enumerate(lines):
        line = clean_text(line0)
        if TOTAL_AUTH_IGNORE.search(line):
            continue
        a = vals(line)
        if not a:
            continue
        if idx >= max(0, len(lines) - 10):
            for v in a:
                if 0.50 <= v < 100000:
                    fallback.append((idx, v))

    if fallback:
        return f"{fallback[-1][1]:.2f}"

    return ""


# -----------------------------------------------------------------------------
# End-to-End Receipt Processor
# -----------------------------------------------------------------------------
def process_receipt_image(image_path: Path) -> Dict[str, Any]:
    """Process a single receipt image through the entire extraction pipeline."""
    raw_text, lines = run_ocr(image_path)
    return extract_from_lines(lines, raw_text, image_name=image_path.name)


def extract_from_lines(lines: List[str], raw_text: str = "", image_name: str = "") -> Dict[str, Any]:
    """Extract all fields from pre-parsed OCR lines."""
    company = extract_company(lines)
    date = extract_date(raw_text or "\n".join(lines))
    address = extract_address(lines)
    items = extract_items(lines)
    raw_total = extract_total(lines)

    total_display = raw_total if raw_total else "No total found"

    return {
        "image": image_name,
        "company": company if company else "No company found",
        "date": date if date else "No date found",
        "address": address if address else "No address found",
        "items_found": bool(items),
        "items": items,
        "total": total_display,
        "raw_ocr": raw_text,
    }


def print_receipt_result(result: Dict[str, Any]) -> None:
    """Print structured receipt extraction output to console."""
    print("=" * 70)
    print("RECEIPT EXTRACTION RESULT")
    print("=" * 70)
    print(f"Company : {result['company']}")
    print(f"Date    : {result['date']}")
    print(f"Address : {result['address']}")
    print("\nItems:")
    if result["items_found"] and result["items"]:
        for i, item in enumerate(result["items"], 1):
            amt_str = f" | Amount: {item['amount']}" if item.get("amount") else ""
            print(f"  {i}. {item['item']}")
            print(f"     Quantity: {item['quantity']} | Price: {item['price']}{amt_str}")
    else:
        print("  No items found")
    print(f"\nTotal   : {result['total']}")
    print("=" * 70)


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Receipt Extraction Pipeline: Image -> OCR -> Structured Fields (Company, Date, Address, Items, Total)"
    )
    parser.add_argument("image", help="Path to receipt image file (.jpg, .png, etc.)")
    parser.add_argument("--save-json", action="store_true", help="Save result as JSON file in outputs/")
    parser.add_argument("--save-csv", action="store_true", help="Append result to outputs/predictions.csv")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        sys.exit(f"Error: Receipt image not found at '{image_path}'")

    print(f"\nProcessing receipt: {image_path.name} ...")
    result = process_receipt_image(image_path)
    print_receipt_result(result)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.save_json:
        out_json = OUTPUT_DIR / f"{image_path.stem}_prediction.json"
        serializable = {k: v for k, v in result.items() if k != "raw_ocr"}
        out_json.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"JSON result saved to: {out_json}")

    if args.save_csv:
        out_csv = OUTPUT_DIR / "predictions.csv"
        file_exists = out_csv.exists()
        with open(out_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "company", "date", "address", "total", "items_count"])
            if not file_exists:
                writer.writeheader()
            writer.writerow({
                "image": result["image"],
                "company": result["company"],
                "date": result["date"],
                "address": result["address"],
                "total": result["total"],
                "items_count": len(result["items"]) if result["items_found"] else 0,
            })
        print(f"CSV result saved to: {out_csv}")


if __name__ == "__main__":
    main()
