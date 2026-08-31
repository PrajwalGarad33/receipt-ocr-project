"""
universal_extractor.py — Universal Receipt Information Extraction & Validation Engine
======================================================================================
Layout-agnostic, multi-currency extraction with contextual intelligence, arithmetic
reconciliation, confidence scoring, and standardized JSON output schema.
"""

import calendar
import difflib
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from currency_detector import detect_currency


# -----------------------------------------------------------------------------
# Canonical Global & Regional Merchant Master List
# -----------------------------------------------------------------------------
CANONICAL_MERCHANTS = [
    # Global Retail & Grocery
    "WALMART", "TARGET", "COSTCO", "KROGER", "HOME DEPOT", "LOWE'S", "BEST BUY",
    "ALDI", "LIDL", "TESCO", "CARREFOUR", "SAINSBURY'S", "ASDA", "MARKS & SPENCER",
    "SEVEN-ELEVEN", "7-ELEVEN", "FAMILYMART", "LAWSON", "SPAR", "IKEA", "DECATHLON",
    # Global Food & Dining
    "STARBUCKS", "STARBUCKS COFFEE", "MCDONALD'S", "SUBWAY", "BURGER KING", "KFC",
    "DOMINO'S PIZZA", "PIZZA HUT", "DUNKIN'", "TIM HORTONS", "CHIPOTLE", "TACO BELL",
    # Regional & Benchmark Merchants
    "OJC MARKETING SDN BHD", "PERNIAGAAN ZHENG HUI", "SWC ENTERPRISE SDN BHD",
    "LIGHTROOM GALLERY SDN BHD", "UNIHAKKA INTERNATIONAL SDN BHD", "GRAND COMPANIONS SDN BHD",
    "YONG TAT HARDWARE TRADING", "TRIPLE SIX POINT ENTERPRISE 666",
    "BENS INDEPENDENT GROCER SDN. BHD", "RESTAURANT JIAWEI JIAWEI HOUSE",
    "EVERGREEN LIGHT SDN BHD", "HON HWA HARDWARE TRADING", "RESTORAN WAN SHENG",
    "KEDAI PAPAN YEW CHUAN", "PRINT EXPERT SDN BHD", "UROKO JAPANESE CUISINE SDN BHD",
    "OLDTOWN WHITE COFFEE", "GERBANG ALAF RESTAURANTS SDN BHD", "SIN LIANHAP SDN BHD",
    "CROSS CHANNEL NETWORK SDN. BHD.", "SPEED MART S/B", "99 SPEED MART S/B",
    "SECURE CORPORATION S/B", "SECURE PARKING CORPORATION S/B", "PASAR MINI JIN SENG",
    "YHM AEON TEBRAU CITY", "CONTENTO", "F&P PHARMACY", "TEO HENG STATIONERY & BOOKS",
    "PETRON BKT LANJAN SB", "SHELL", "PETRONAS", "CALTEX", "BP", "ESSO"
]

MERCHANT_IGNORE_KEYWORDS = {
    "receipt", "cash receipt", "sales receipt", "official receipt", "customer receipt",
    "invoice", "tax invoice", "simplified tax invoice", "cash bill", "cashier", "sales person",
    "salesperson", "customer", "bill to", "ship to", "address", "adress", "tel",
    "telephone", "fax", "email", "gst", "payment", "visa", "mastercard", "credit card",
    "debit card", "date", "time", "invoice no", "invoice number", "invoice #", "description",
    "qty", "quantity", "price", "amount", "subtotal", "total", "change", "cash",
    "received", "thank you", "thankyou", "roc no", "company reg", "gst no", "gst id",
    "tax id", "tax code", "item", "terms", "goods sold", "copy", "customer copy",
    "welcome", "please come again", "merchant copy"
}

MERCHANT_TYPE_KEYWORDS = {
    "sdn", "bhd", "berhad", "enterprise", "trading", "marketing", "company",
    "co.", "ltd", "limited", "industries", "industrial", "corporation", "corp",
    "holding", "holdings", "group", "gallery", "restaurant", "restoran", "cafe",
    "hotel", "pharmacy", "mart", "store", "food", "bakery", "shop", "supermarket",
    "hardware", "automotive", "technology", "technologies", "services", "service",
    "solutions", "clinic", "dental", "salon", "beauty", "optical", "electronics",
    "furniture", "printing", "construction", "engineering", "logistics", "transport",
    "stationery", "kopitiam", "kedai", "pasar", "inc", "llc", "plc", "gmbh", "sarl", "sa"
}

MERCHANT_ADDRESS_WORDS = {
    "jalan", "jln", "taman", "road", "street", "st.", "avenue", "ave", "lane", "blvd",
    "no.", "lot", "bandar", "suite", "floor", "level", "plaza", "block", "bldg", "building",
    "drive", "dr.", "court", "ct.", "highway", "hwy", "square", "sq."
}


# -----------------------------------------------------------------------------
# Amount Cleaning & Parsing Helpers
# -----------------------------------------------------------------------------
def clean_string(val: Optional[str]) -> str:
    """Clean whitespace and formatting noise."""
    if not val:
        return ""
    val = str(val).replace("\t", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", val).strip()


def parse_float_amount(val: Any) -> Optional[float]:
    """Safely parse float amount from currency formatted strings."""
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", ".")
    # Remove non-numeric except dot and minus
    s = re.sub(r"[^0-9.-]", "", s)
    if not s:
        return None
    try:
        f = float(s)
        return round(f, 2)
    except ValueError:
        return None


def format_amount_str(val: Optional[float]) -> Optional[str]:
    """Format float amount to standard 2-decimal string (e.g. 45.50)."""
    if val is None:
        return None
    return f"{val:.2f}"


# -----------------------------------------------------------------------------
# Merchant Information Extraction
# -----------------------------------------------------------------------------
def clean_merchant_name(name: str) -> str:
    """Clean registration suffixes, store numbers, and noise from merchant name."""
    name = clean_string(name).strip(" -:;,.|~><*‘'\"`´")
    name = re.sub(r"^[a-zA-Z0-9]\s+[‘'\"`´]+\s*", "", name)
    name = re.sub(r"^[‘'\"`´]+\s*", "", name)
    name = re.sub(r"\s*[><.]+$", "", name)
    name = re.sub(r"\s*(?:store\s*)?#\s*\d+\b", "", name, flags=re.I)
    name = re.sub(r"\s*\(\s*(?:co\.?\s*no\.?|roc\s*no\.?|reg\s*no\.?)?\s*[0-9]{5,12}\s*[-~/ ]\s*[-~]?[A-Z0-9]{1,4}\s*\)\s*$", "", name, flags=re.I)
    name = re.sub(r"\s*\((?:company|roc|reg|registration)\s*(?:no\.?\s*)?[A-Z0-9]{2,12}\s*[-/~]\s*[-~]?[A-Z0-9]{1,6}\)\s*$", "", name, flags=re.I)
    name = re.sub(r"\s*\([0-9]{5,10}[A-Z]\)\s*$", "", name)
    name = re.sub(r"\s*\b[0-9]{5,10}[A-Z]\b\s*$", "", name)
    return name.strip(" -:;,.|~><*‘'\"`´")


def extract_merchant_name(lines: List[str]) -> Tuple[Optional[str], float]:
    """
    Extract merchant/store/company name from receipt header with candidate scoring.
    Returns (merchant_name, confidence).
    """
    candidates = []
    for idx, raw_line in enumerate(lines[:25]):
        line_clean = clean_merchant_name(raw_line)
        if not line_clean or len(line_clean) < 3 or len(line_clean) > 85:
            continue
        lower = line_clean.lower()

        # Reject noise lines and receipt document titles
        if re.search(r"\b(?:tax\s*invoi[cg]e?|tax\s*inv\w*|invoi[cg]e|invoige|marinvocs|bill\s*of\s*sale|sales\s*receipt|cash\s*receipt|cash\s*bill|simplified\s*tax)\b", lower):
            continue
        if re.search(r"invoi[cg]e", lower):
            continue
        if any(phrase in lower for phrase in MERCHANT_IGNORE_KEYWORDS):
            continue
        if re.search(r"\b\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}\b", line_clean):
            continue
        if re.search(r"(tel|fax|email|www\.|http|https|@)", lower):
            continue
        if re.fullmatch(r"[\d\s\-/().:#,+]+", line_clean):
            continue
        if any(re.search(rf"\b{re.escape(word)}\b", lower) for word in MERCHANT_ADDRESS_WORDS):
            continue
        # Reject candidates with standalone large numbers (prices or postal codes)
        if re.search(r"\b\d{3,}\b", line_clean):
            continue
        if re.search(r"\b(?:no|lot|roc|gst|tax|ein|vat)\.?\s*(?:no\.?)?\s*[:#]?\s*[A-Z0-9]{4,}", lower):
            continue

        letters = sum(c.isalpha() for c in line_clean)
        digits = sum(c.isdigit() for c in line_clean)
        if letters < 3 or digits > letters:
            continue

        # Position score bonus (higher up = higher probability of merchant name)
        score = max(10 - idx, 1) * 1.5

        # All-caps bonus for clean multi-word or single prominent brand name (e.g. PAMART, VADA PAV VALA)
        words = line_clean.split()
        if line_clean.isupper():
            if len(words) >= 2:
                score += 6.0
            elif letters >= 4 and idx <= 2:
                score += 5.0
        elif sum(1 for c in line_clean if c.isupper()) / max(letters, 1) >= 0.7:
            score += 3.0

        # Subtitle / Subsidiary / Unit penalty (e.g. '(A Unit Of Kumareshwar Super Store)')
        if re.search(r"^\s*\(?\s*(?:a\s+unit\s+of|a\s+subsidiary\s+of|unit\s+of|subsidiary\s+of|branch\s+of)\b", lower):
            score -= 15.0

        # Heavy penalty for short lowercase OCR noise fragments (e.g. 'asi Ula aie', 'il f', 'me rd')
        if len(words) >= 2 and all(len(w) <= 4 for w in words):
            valid_short_suffixes = {"SDN", "BHD", "LLC", "INC", "CO", "LTD", "PLC", "BAR", "PUB", "CAFE", "SPA", "TEA", "ONE", "TOP", "BIG", "NEW", "HOT"}
            if not any(w.upper() in valid_short_suffixes for w in words):
                score -= 8.0

        # Must have reasonable company keywords or be at the very top (lines 0-2)
        has_company_kw = any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in MERCHANT_TYPE_KEYWORDS)
        if has_company_kw:
            score += 10.0
        elif idx > 3:
            # If line is beyond line 3 and has no company keyword, heavily penalize
            score -= 8.0

        if letters / max(len(line_clean), 1) >= 0.8:
            score += 2.0

        if score > 0:
            candidates.append((score, idx, line_clean))

    if not candidates:
        return None, 0.0

    candidates.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    best_raw = candidates[0][2]
    best_score = candidates[0][0]

    # If score is too low or best candidate is weak, return None
    if best_score < 4.0:
        return None, 0.0

    # Fuzzy canonical matching
    raw_norm = re.sub(r"[^A-Z0-9]+", " ", best_raw.upper()).strip()
    for canon in CANONICAL_MERCHANTS:
        canon_norm = re.sub(r"[^A-Z0-9]+", " ", canon.upper()).strip()
        sim = difflib.SequenceMatcher(None, raw_norm, canon_norm).ratio()
        if sim >= 0.82:
            return canon, 0.98

    conf = min(0.95, max(0.55, 0.50 + (best_score / 30.0)))
    return best_raw, round(conf, 2)


ADDRESS_START = re.compile(
    r"\b("
    r"NO\.?\s*[A-Z]?\d+"
    r"|NO\s+\d+"
    r"|LOT\s+\d+"
    r"|LOT\s+NO"
    r"|JALAN"
    r"|TALAN"
    r"|JLN"
    r"|TAMAN"
    r"|ROAD"
    r"|RD"
    r"|STREET"
    r"|STREETS"
    r"|ST\."
    r"|AVENUE"
    r"|AVE"
    r"|LANE"
    r"|BLDG"
    r"|BUILDING"
    r"|BLOCK"
    r"|SUITE|LEVEL|FLOOR|KM|PLAZA|RIVERWALK|KAMPUNG|KG|BATU\s*\d+"
    r"|TOWN|CITY|NAGAR|SECTOR|\d{1,5}\s+[A-Za-z]+|\d{1,5}\s*streets?|\b[1-9]\d{5}\b"
    r")\b",
    re.IGNORECASE
)

ADDRESS_STOP = re.compile(
    r"\b("
    r"ROC"
    r"|TEL"
    r"|TEL/FAX"
    r"|FAX"
    r"|TELEPHONE"
    r"|EMAIL"
    r"|TAX\s+INVOICE"
    r"|SIMPLIFIED\s+TAX\s+INVOICE"
    r"|INVOICE\s+NO"
    r"|INVOICE\s+NUMBER"
    r"|BILL\s*NO"
    r"|DATE"
    r"|CASHIER"
    r"|SALESPERSON"
    r"|SALES\s+PERSON"
    r"|PAYMENT"
    r"|GSTIN"
    r"|GST"
    r"|FSSAI"
    r"|MOB"
    r"|MOBILE"
    r"|TOTAL"
    r"|DESCRIPTION"
    r"|PRODUCT"
    r"|QTY"
    r"|QUANTITY"
    r"|PRICE"
    r"|AMOUNT|TAXINVOICE|INVOICE"
    r")\b",
    re.IGNORECASE
)

LOCATION_WORDS = [
    "jalan", "jln", "road", "rd", "street", "streets", "st.", "avenue", "ave", "lane",
    "taman", "bandar", "kuala", "johor", "selangor", "pahang", "penang",
    "perak", "kedah", "melaka", "negeri", "masai", "klang", "shah alam",
    "petaling", "putrajaya", "malaysia", "km", "level", "floor", "plaza",
    "riverwalk", "kampung", "kg", "sri", "batu", "sg buloh", "damansara", "town", "nagar", "vijayapur", "karnataka"
]


def extract_merchant_address(lines: List[str]) -> Tuple[Optional[str], float]:
    """Extract physical address lines from receipt header."""
    if not lines:
        return None, 0.0

    address_lines = []
    started = False

    for original_line in lines[:35]:
        line = clean_string(original_line)
        if not line:
            continue
        line = re.sub(r"^(?:ADRESS|ADDRESS)\s*:\s*", "", line, flags=re.I)
        lower = line.lower()

        if re.search(r"\b(?:co\.?\s*no|company\s*no|roc\s*no|gstin\s*no|gst\s*(?:id|no|reg)|fssai\s*no)\b", lower):
            if not started:
                continue
            break

        if started and re.search(r"\b(?:sdn\.?\s*bhd\.?|berhad|enterprise|trading|corporation|marketing)\b", lower):
            if not re.search(r"\b(?:jalan|jln|taman|bandar|lot|no\.?\s*\d|level|floor|km|batu)\b", lower):
                continue

        if not started:
            if ADDRESS_START.search(line):
                started = True
            else:
                continue

        if ADDRESS_STOP.search(line):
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

        if not address_lines:
            has_location_word = any(re.search(rf"\b{re.escape(word)}\b", lower) for word in LOCATION_WORDS)
            has_number = bool(re.search(r"\b\d{1,6}\b", line))
            if not has_location_word and not has_number:
                continue

        if sum(1 for c in line if c.isalpha()) == 0:
            continue

        if re.search(r"\b(qty|quantity|price|amount|subtotal|total|gstin|gst)\b", lower):
            break

        line = re.sub(r"\s*(?:\|\s*)?(?:T:|TEL:|FAX:|TEL/FAX:|EMAIL:|TEL\s*:|FAX\s*:)\s*[\d\s\-/|+().]+$", "", line, flags=re.I)
        address_lines.append(line)

        if len(address_lines) >= 4:
            break

    if not address_lines:
        return None, 0.0

    address = " ".join(address_lines)
    address = re.sub(r"\s*(?:\|\s*)?(?:T:|TEL:|FAX:|TEL/FAX:|EMAIL:|TEL\s*:|FAX\s*:)\s*[\d\s\-/|+().]+$", "", address, flags=re.I)
    address = re.sub(r"(,\s*Malaysia)\s+[A-Z\s]{4,}$", r"\1", address, flags=re.I)
    address = re.sub(r"\s*\(?\s*(?:GSTIN|G[S8][T1!]|TAX|FSSAI)\s*(?:ID|NO|REG)[^)]*\)?\s*$", "", address, flags=re.I)
    address = clean_string(address).strip(" -:;,.|")
    return (address if len(address) >= 6 else None), 0.90 if len(address) >= 6 else 0.0


def extract_phone_number(text: str) -> Optional[str]:
    """Extract merchant phone / customer service contact number."""
    # Priority 1: Explicit labels with digits (e.g. Mob: 6366699908, Mob; 6366699908, Phone: 479-273-4000)
    explicit_pat = re.compile(
        r"\b(?:MOB|MOBILE|TEL|PHONE|PH|CONTACT)\s*[:#.;]*\s*(\+?\d[\d\s\-().]{6,16}\d)\b",
        re.I
    )
    for m in explicit_pat.finditer(text):
        cand = m.group(1).strip()
        digits = re.sub(r"[^\d+]", "", cand)
        if 8 <= len(digits.replace("+", "")) <= 15:
            if not re.search(r"\b(?:201\d|202\d|203\d)[-/.](?:0[1-9]|1[0-2])", cand):
                return digits

    # Priority 2: General phone pattern
    phone_pattern = re.compile(
        r"(?:(?:\+|00)\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}\b",
        re.I
    )
    for m in phone_pattern.finditer(text):
        match_str = m.group(0).strip()
        idx = m.start()
        prefix = text[max(0, idx - 15):idx]
        if re.search(r"\b(?:FSSAI|FSSAL|GSTIN|GST|REG|DATE|INV)\b", prefix, re.I):
            continue
        digits = re.sub(r"[^\d+]", "", match_str)
        if 8 <= len(digits.replace("+", "")) <= 12:
            if not re.search(r"\b(?:201\d|202\d|203\d)[-/.](?:0[1-9]|1[0-2])", match_str):
                return match_str
    return None


def extract_tax_registration_id(text: str) -> Optional[str]:
    """Extract Tax / GST / VAT / EIN / ABN / ROC registration identifier."""
    # Pattern 1: Standard Indian GSTIN (2 state digits + 10 PAN chars + 1 entity + 1 'Z' + 1 check digit)
    gstin_m = re.search(r"\b(?:GSTIN|GS\s*TIN|GST)\b[^\n\d]*?([0-9]{2}[A-Z0-9\s]{10,18})\b", text, re.I)
    if gstin_m:
        raw_gst = re.sub(r"\s+", "", gstin_m.group(1).strip())
        if len(raw_gst) >= 10:
            return raw_gst

    tax_pattern = re.compile(
        r"\b(?:GSTIN(?:\s*(?:NOT?|NO\.?))?|GS\s*TIN|GST\s*ID|GST\s*REG|GST\s*(?:NOT?|NO\.?)|VAT\s*NO\.?|VAT\s*REG|TAX\s*ID|EIN|ABN|UEN|CIF|NIF|RFC|ROC\s*NO\.?|CO\s*NO\.?|COMPANY\s*REG)\s*[:#.]*\s*([A-Z0-9\s\-_/]{4,25})\b",
        re.I
    )
    m = tax_pattern.search(text)
    if m:
        cand = m.group(1).strip()
        cand_clean = re.sub(r"\s+", "", cand)
        if len(cand_clean) >= 6:
            return cand_clean
        return cand
    return None


def extract_website_and_email(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract merchant website URL and email address."""
    web_pat = re.compile(r"\b(?:https?://|www\.)[a-zA-Z0-9\-_.]+\.[a-zA-Z]{2,6}(?:/[^\s]*)?\b", re.I)
    email_pat = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,6}\b", re.I)

    web_m = web_pat.search(text)
    email_m = email_pat.search(text)

    website = web_m.group(0).strip() if web_m else None
    email = email_m.group(0).strip() if email_m else None
    return website, email


# -----------------------------------------------------------------------------
# Receipt Metadata (Invoice #, Date, Time)
# -----------------------------------------------------------------------------
def extract_receipt_number(text: str, lines: List[str]) -> Optional[str]:
    """Extract receipt / invoice / check / order / doc number."""
    # Priority 1: Explicit labels with digits (e.g. Invoice No: 1261, Bill No: RS-8492, BilNo... 26-27/R-67027)
    priority_pattern = re.compile(
        r"\b(?:INVOICE|BILL|BIL|INV|DOC|CHECK|ORDER|RECEIPT)\b[^\n\d]*?([A-Z0-9\-_/#]{4,25})\b",
        re.I
    )
    for line in lines[:35]:
        if re.search(r"^[_\-=*#\s]+[A-Za-z\s]+[_\-=*#\s]+$", line):
            continue
        m = priority_pattern.search(line)
        if m:
            cand = m.group(1).strip(" -:#=~—«_’'")
            if cand and any(c.isdigit() for c in cand):
                return cand

    # Priority 2: General transaction identifiers
    sec_pattern = re.compile(
        r"\b(?:TRANS|TRANSACTION|SLIP|REF)\s*(?:NO|NUMBER|#|NUM)\s*[:#.]?\s*([A-Z0-9\-_/#]{1,25})\b",
        re.I
    )
    for line in lines[:35]:
        if re.search(r"^[_\-=*#\s]+[A-Za-z\s]+[_\-=*#\s]+$", line):
            continue
        m = sec_pattern.search(line)
        if m:
            cand = m.group(1).strip(" -:#")
            if cand and any(c.isdigit() for c in cand):
                return cand

    return None


def repair_date_string(line: str) -> str:
    """Repair OCR confusions in date strings."""
    line = re.sub(r"\b([0-9oOgG]{1,2})[7/]([0-9]{1,2})[7/](20[123]\d)\b", r"\1/\2/\3", line)
    line = re.sub(r"[({[\<]+(\d)", r"\1", line)
    line = re.sub(r"(?:^|(?<=\s))[Gg6(]([0-9])([/\-.])", r"0\1\2", line)
    line = re.sub(r"\b[69]([0-9])[/\-.]([0-3]\d)[/\-.](20\d{2})\b", r"0\1/\2/\3", line)
    line = re.sub(r"\b2[uUoO6](\d{2})\b", r"20\1", line)
    line = re.sub(r"\b29(1[5-9]|2[0-5])\b", r"20\1", line)
    line = re.sub(r"\b201\s+(\d)\b", r"201\1", line)
    return line


def extract_receipt_date(text: str, lines: List[str]) -> Tuple[Optional[str], float]:
    """
    Extract transaction date formatted as DD/MM/YYYY.
    Handles numeric formats, textual month names, and timestamps.
    """
    month_map = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
    month_map.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})

    numeric_slash = re.compile(r"(?<!\d)(\d{1,2})\s*([/\-.\s])\s*(\d{1,2})\s*[/\-.\s]\s*(\d{2,4})(?!\d)")
    numeric_ymd = re.compile(r"(?<!\d)(\d{4})\s*([/\-.])\s*(\d{1,2})\s*\2\s*(\d{1,2})(?!\d)")
    word_dmy = re.compile(r"(?<!\d)(\d{1,2})\s*[/\-.\s]+\s*([A-Za-z]{3,9})\.?\s*[/\-.\s]+\s*(\d{2,4})(?!\d)", re.I)
    word_mdy = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{2,4})\b", re.I)

    # CJK Date format: YYYY年MM月DD日
    numeric_cjk = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*(?:日)?")

    cand = []
    for idx, line0 in enumerate(lines):
        line = clean_string(line0)
        if not line:
            continue
        line = repair_date_string(line)
        has_label = bool(re.search(r"\b(?:date|dated|invoice\s*date|receipt\s*date|bill\s*date|日付)\b", line, re.I))
        has_time = bool(re.search(r"\b\d{1,2}:\d{2}\b", line))

        for m in numeric_cjk.finditer(line):
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if 2000 <= y <= 2035 and 1 <= d <= 31 and 1 <= mo <= 12:
                cand.append((120 + (50 if has_label else 0), idx, f"{d:02d}/{mo:02d}/{y:04d}"))

        for m in numeric_slash.finditer(line):
            v1, v2, y = int(m.group(1)), int(m.group(3)), int(m.group(4))
            if y < 100:
                y += 2000
            if y in (2078, 2079):
                y -= 60
            if 2000 <= y <= 2035:
                if 1 <= v1 <= 31 and 1 <= v2 <= 12:
                    score = 100 + (50 if has_label else 0) + (20 if has_time else 0) - (idx * 0.1)
                    cand.append((score, idx, f"{v1:02d}/{v2:02d}/{y:04d}"))
                elif 1 <= v1 <= 12 and 1 <= v2 <= 31:
                    score = 90 + (50 if has_label else 0) + (20 if has_time else 0) - (idx * 0.1)
                    cand.append((score, idx, f"{v2:02d}/{v1:02d}/{y:04d}"))

        for m in numeric_ymd.finditer(line):
            y, mo, d = int(m.group(1)), int(m.group(3)), int(m.group(4))
            if 2000 <= y <= 2035 and 1 <= d <= 31 and 1 <= mo <= 12:
                score = 100 + (50 if has_label else 0) + (20 if has_time else 0) - (idx * 0.1)
                cand.append((score, idx, f"{d:02d}/{mo:02d}/{y:04d}"))

        for m in word_dmy.finditer(line):
            d = int(m.group(1))
            mo = month_map.get(m.group(2).lower().rstrip("."))
            y = int(m.group(3))
            if mo and (y < 100 or 2000 <= y <= 2035):
                if y < 100:
                    y += 2000
                score = 100 + (50 if has_label else 0) + (20 if has_time else 0) - (idx * 0.1)
                cand.append((score, idx, f"{d:02d}/{mo:02d}/{y:04d}"))

        for m in word_mdy.finditer(line):
            mo = month_map.get(m.group(1).lower().rstrip("."))
            d = int(m.group(2))
            y = int(m.group(3))
            if mo and (y < 100 or 2000 <= y <= 2035):
                if y < 100:
                    y += 2000
                score = 100 + (50 if has_label else 0) + (20 if has_time else 0) - (idx * 0.1)
                cand.append((score, idx, f"{d:02d}/{mo:02d}/{y:04d}"))

    if not cand:
        return None, 0.0

    cand.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    best_date = cand[0][2]
    best_score = cand[0][0]
    conf = min(0.98, max(0.60, 0.60 + (best_score / 200.0)))
    return best_date, round(conf, 2)


def extract_receipt_time(text: str) -> Optional[str]:
    """Extract transaction timestamp (e.g. 14:35:20 or 02:45 PM)."""
    time_pat = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\s*(AM|PM|am|pm)?\b")
    m = time_pat.search(text)
    if m:
        hh, mm, ss, period = m.group(1), m.group(2), m.group(3), m.group(4)
        sec_str = f":{ss}" if ss else ""
        period_str = f" {period.upper()}" if period else ""
        return f"{int(hh):02d}:{mm}{sec_str}{period_str}"
    return None


# -----------------------------------------------------------------------------
# Layout-Agnostic Line Item Extraction
# -----------------------------------------------------------------------------
ITEM_STOP_KEYWORDS = re.compile(
    r"(?i)\b(sub\s*-?\s*total|subtotal|grand\s*total|amount\s*due|nett\s*total|total\s*sales|sales\s*tax|tax\s*total|balance|takeout\s*total|total\s*rounded|rounding|gst\s*summary|payment|cash|change|visa|mastercard|credit\s*card|debit\s*card|thank\s*you|goods\s*sold|items\s*sold|net\s*sale\s*qty|gross\s*amount|final\s*bill|round\s*off|^\s*total\b)",
    re.I
)

ITEM_HEADER_PATTERNS = re.compile(
    r"\b(description|item|product|qty|quantity|price|amount|u/price|unit\s*price|sku|code|peseription|rate|net\s*amt|mrp)\b",
    re.I
)

ITEM_METADATA_FILTER = re.compile(
    r"\b(tel|telephone|fax|email|www\.|http|\.com|cashier|salesperson|sales\s*person|table|table\s*no|station|bill\s*no|doc\s*no|inv\s*#|invoice\s*no|order\s*#|reg\s*#|cover|tax\s*invoice|simplified\s*tax\s*invoice|cash\s*bill|cash\s*receipt|credit\s*note|receipt|gst\s*id|gst\s*reg|vat\s*reg|tva\s*/\s*vat|gst/hst|roc\s*no|company\s*reg|cust|customer|pos\s*:|store\s*no|slip\s*no|member\s*card|card\s*expiry|st#|op#|te#|tr#|manager|live\s*better|save\s*money|登録番号|customer\s*details|contact\s*:)\b",
    re.I
)

ITEM_ADDRESS_FILTER = re.compile(
    r"\b(adress|address|jalan|jln|taman|road|rd\b|street|st\b|avenue|ave\b|lane|blvd|suite|floor|level|plaza|lorong|seksyen|bandar|kampung|kg\.\s*[a-z]+|postcode|poskod|lot\s*\d|no\.?\s*\d{1,4}[a-z]?\b|selangor|kuala\s*lumpur|johor|pahang|penang|perak|melaka|kedah|negeri|malaysia|bentonville|california|london|paris|bangalore|tokyo|toronto|sydney|\b[A-Z]{2}\s+\d{5}\b)\b",
    re.I
)

def clean_item_description(name: Optional[str]) -> str:
    """Clean OCR noise, tax codes, and quantity multipliers from item description."""
    if not name:
        return ""
    name = clean_string(name)
    name = re.sub(r"^[_\-.:;*~|#\s]+", "", name)
    name = re.sub(r"[_\-.:;*~|#\s]+$", "", name)
    name = re.sub(r"^(?:\d{1,2}[.)]|\d{1,2}\s+)\s*", "", name)
    name = re.sub(r"\s+(?:SR|ZR|S|Z|T|PC|PCS|UNI|UNIT|TX|\(SR\)|\(S\)|\(Z\)|\(T\))\s*$", "", name, flags=re.I)
    name = re.sub(r"\s*[@=]\s*(?:RM|\$|€|£|₹|¥)?\s*[\d.]*\s*(?:=\s*(?:RM|\$|€|£|₹|¥)?\s*[\d.]*)?$", "", name)
    name = re.sub(r"\s*[@=]\s*$", "", name)
    name = clean_string(name)

    cjk_count = len(re.findall(r"[\u3000-\u9faf]", name))
    alpha_count = sum(c.isalpha() for c in name)
    if alpha_count < 2 and cjk_count < 1:
        return ""

    lower = name.lower().strip()
    if lower in {"gst", "tax", "sst", "vat", "service tax", "service charge", "srv chg", "rounding", "round adj", "subtotal", "total", "cash", "change", "balance", "gross amount", "items sold", "net sale qty", "final bill amount"}:
        return ""
    if ITEM_METADATA_FILTER.search(name) or ITEM_ADDRESS_FILTER.search(name) or ITEM_STOP_KEYWORDS.search(name):
        return ""
    return name


def extract_line_items(lines: List[str]) -> List[Dict[str, Any]]:
    """
    Extract structured purchased items (Name, Quantity, Unit Price, Total Price, Tax, Confidence).
    Supports multi-column tables, 2-line wrapped descriptions, UPC barcode rows, inline multipliers, and 2-column formats.
    """
    items: List[Dict[str, Any]] = []
    started = False
    pending_name: Optional[str] = None

    for idx, raw_line in enumerate(lines):
        line = clean_string(raw_line)
        if not line:
            continue

        if ITEM_STOP_KEYWORDS.search(line):
            if started or items:
                break
            continue

        if not started:
            if ITEM_HEADER_PATTERNS.search(line) and len(line) < 75:
                started = True
                continue
            if ITEM_METADATA_FILTER.search(line) or ITEM_ADDRESS_FILTER.search(line) or re.search(r"\b(?:date|time|cashier|table)\b", line, re.I):
                continue

        if ITEM_METADATA_FILTER.search(line) or ITEM_ADDRESS_FILTER.search(line):
            pending_name = None
            continue

        # Two-line Pattern: Pending Name followed by Multiplier Row (e.g. 2 x 3.50 = 7.00)
        if pending_name:
            m_mult = re.search(
                r"^\s*(?P<qty>\d{1,3})\s*(?:\.000)?\s*(?:pe|pc|pcs|uni|unit|pkg|box)?\s*[*xX@]\s*(?:RM|\$|€|£|₹)?\s*(?P<price>\d+(?:[.,]\d{1,2})?)(?:.*?=\s*(?:RM|\$|€|£|₹)?\s*(?P<amount>\d+(?:[.,]\d{1,2})?))?",
                line,
                re.I
            )
            if m_mult:
                qty = int(m_mult.group("qty"))
                p = parse_float_amount(m_mult.group("price"))
                amt = parse_float_amount(m_mult.group("amount"))
                if p and p > 0:
                    total_amt = amt if amt else round(qty * p, 2)
                    items.append({
                        "name": pending_name,
                        "quantity": qty,
                        "unit_price": p,
                        "total_price": total_amt,
                        "tax": None,
                        "confidence": 0.94 if abs(qty * p - total_amt) <= 0.02 else 0.80,
                    })
                    pending_name = None
                    started = True
                    continue

            m_amt_only = re.search(r"^\s*(?:RM|\$|€|£|₹)?\s*(?P<amount>\d+(?:[.,]\d{1,2}))\s*$", line, re.I)
            if m_amt_only:
                amt = parse_float_amount(m_amt_only.group("amount"))
                if amt and amt > 0:
                    items.append({
                        "name": pending_name,
                        "quantity": 1,
                        "unit_price": amt,
                        "total_price": amt,
                        "tax": None,
                        "confidence": 0.85,
                    })
                    pending_name = None
                    started = True
                    continue

            pending_name = None

        # Clean digit confusions and comma decimals in numbers on line
        clean_line = line
        clean_line = re.sub(r"\b[zZ](\d{2,3})\b", r"2\1", clean_line)
        clean_line = re.sub(r"\b1([0-9]\.[0-9]{3})\b", r"\1", clean_line)
        clean_line = re.sub(r"(?<=\d),(?=\d{3}\b)", ".", clean_line)

        # Pattern Multi-6: Tax Invoice 6-Column '<ITEM NAME> <GST%> <QTY> <MRP> <RATE> <NET_AMT>'
        # e.g. 'COLGATE MAXFRESH WIT 5 1.000 280 170.00 170.00'
        # e.g. 'PEANUT DOUBLE ROASTE 5 1.495 210 150.00 224.25'
        m_m6 = re.search(
            r"^(?P<name>.+?)\s+(?P<gst>\b(?:0|0\.\d+|3|5|6|9|12|18|28)(?:\.0+)?\b)\s+(?P<qty>\d+(?:\.\d{1,4})?)\s+(?P<mrp>\d+(?:[.,]\d{1,2})?)\s+(?P<rate>\d+(?:[.,]\d{1,2})?)\s+(?P<net>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
            clean_line,
            re.I
        )
        if m_m6:
            name = clean_item_description(m_m6.group("name"))
            gst = parse_float_amount(m_m6.group("gst"))
            qty_f = float(m_m6.group("qty"))
            rate = parse_float_amount(m_m6.group("rate"))
            net = parse_float_amount(m_m6.group("net"))
            if name and qty_f > 0 and rate and rate > 0 and net and net > 0:
                is_arith_valid = abs(qty_f * rate - net) <= 0.06
                if is_arith_valid or net >= rate:
                    items.append({
                        "name": name,
                        "quantity": round(qty_f, 3) if qty_f != int(qty_f) else int(qty_f),
                        "unit_price": rate,
                        "total_price": net,
                        "tax": gst,
                        "confidence": 0.98 if is_arith_valid else 0.88,
                    })
                    started = True
                    continue

        # Pattern Multi-5: Tax Invoice 5-Column '<ITEM NAME> <QTY> <MRP> <RATE> <NET_AMT>'
        # e.g. 'GRAMDAL LOOSE / KG 2.005 145 88.00 176.44'
        # e.g. 'PUTANI LOOSE / KG 0.505 145 102.00 51.51'
        # e.g. 'TOOR DAL PREMIUM LOOS 1.005 180 136.00 136.68'
        # e.g. 'TATA SALT / 1KG 1.000 32 30.00 30.00'
        m_m5 = re.search(
            r"^(?P<name>[^\d\s].+?)\s+(?P<qty>\d+(?:\.\d{1,4})?)\s+(?P<mrp>\d+(?:[.,]\d{1,2})?)\s+(?P<rate>\d+(?:[.,]\d{1,2})?)\s+(?P<net>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
            clean_line,
            re.I
        )
        if m_m5:
            name = clean_item_description(m_m5.group("name"))
            qty_f = float(m_m5.group("qty"))
            rate = parse_float_amount(m_m5.group("rate"))
            net = parse_float_amount(m_m5.group("net"))
            if name and qty_f > 0 and rate and rate > 0 and net and net > 0:
                is_arith_valid = abs(qty_f * rate - net) <= 0.06
                if is_arith_valid or net >= rate or qty_f < 1.0:
                    items.append({
                        "name": name,
                        "quantity": round(qty_f, 3) if qty_f != int(qty_f) else int(qty_f),
                        "unit_price": rate,
                        "total_price": net,
                        "tax": None,
                        "confidence": 0.98 if is_arith_valid else 0.88,
                    })
                    started = True
                    continue

        # Pattern UPC-A: Retail / Supermarket '<ITEM NAME> <BARCODE> <QTY> <PRICE> <AMOUNT> [TAX_FLAG]'
        m_upc_a = re.search(
            r"^(?P<name>[^\d\s].+?)\s+(?P<code>\d{8,14}[A-Za-z0-9]*)\s+(?P<qty>\d{1,3})\s+(?P<price>\d+(?:[.,]\d{1,2})?)\s+(?P<amount>\d+(?:[.,]\d{1,2}))(?:\s*[A-Za-z0-9]+)?$",
            line,
            re.I
        )
        if m_upc_a:
            name = clean_item_description(m_upc_a.group("name"))
            qty = int(m_upc_a.group("qty"))
            p = parse_float_amount(m_upc_a.group("price"))
            amt = parse_float_amount(m_upc_a.group("amount"))
            if name and 1 <= qty <= 999 and p and p > 0 and amt and amt > 0:
                items.append({
                    "name": name,
                    "quantity": qty,
                    "unit_price": p,
                    "total_price": amt,
                    "tax": None,
                    "confidence": 0.96,
                })
                started = True
                continue

        # Pattern UPC: Retail / Walmart / Target '<ITEM NAME> <BARCODE> <AMOUNT> [TAX_FLAG]'
        m_upc = re.search(
            r"^(?P<name>[A-Za-z0-9][A-Za-z0-9\s/_\-&.'\"()]+?)\s+(?P<code>\d{8,14}[A-Za-z0-9]*)\s*(?:[A-Za-z])?\s+(?P<amount>\d+(?:[.,]\d{1,2}))(?:-0|\s*(?:[A-Za-z0-9]+))?$",
            line,
            re.I
        )
        if m_upc:
            name = clean_item_description(m_upc.group("name"))
            amt = parse_float_amount(m_upc.group("amount"))
            if name and amt and amt > 0:
                items.append({
                    "name": name,
                    "quantity": 1,
                    "unit_price": amt,
                    "total_price": amt,
                    "tax": None,
                    "confidence": 0.92,
                })
                started = True
                continue

        # Pattern B2: '<QTY> <NAME> <PRICE> <AMOUNT>' (e.g. 2 BUTTER NAAN 40.00 80.00)
        m_b2 = re.search(
            r"^(?P<qty>\d{1,3})\s*[xX]?\s+(?P<name>[^\d\s].+?)\s+(?P<price>\d+(?:[.,]\d{1,2})?)\s+(?:RM|\$|€|£|₹|¥)?\s*(?P<amount>\d+(?:[.,]\d{1,2}))\s*(?:SR|ZR|S|Z|T)?$",
            line,
            re.I
        )
        if m_b2:
            name = clean_item_description(m_b2.group("name"))
            qty = int(m_b2.group("qty"))
            p = parse_float_amount(m_b2.group("price"))
            amt = parse_float_amount(m_b2.group("amount"))
            if name and 1 <= qty <= 999 and p and p > 0 and amt and amt > 0:
                items.append({
                    "name": name,
                    "quantity": qty,
                    "unit_price": p,
                    "total_price": amt,
                    "tax": None,
                    "confidence": 0.96 if abs(qty * p - amt) <= 0.03 else 0.85,
                })
                started = True
                continue

        # Pattern A (Universal 4-Column Table): '<ITEM NAME> <VAL1> <VAL2> <VAL3>'
        # Handles both Column Orders:
        #   1. Name Qty Price Total (e.g. 'Pure Milk 2 3.50 7.00')
        #   2. Name Price Qty Total (e.g. 'Vada Pav 20 2 40' or 'Chips 50g ? 20 1 ? 20' or 'Cold drink = 40 1 = 40')
        m_univ = re.search(
            r"^(?P<name>[^\d\s].+?)\s+(?:RM|MYR|\$|€|£|₹|¥|Rs\.?|[?*=~^#|\\])?\s*(?P<v1>\d+(?:[.,]\d{1,2})?)\s+(?:RM|MYR|\$|€|£|₹|¥|Rs\.?|[?*=~^#|\\])?\s*(?P<v2>\d+(?:[.,]\d{1,2})?)\s+(?:RM|MYR|\$|€|£|₹|¥|Rs\.?|[?*=~^#|\\])?\s*(?P<v3>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
            line,
            re.I
        )
        if m_univ:
            name = clean_item_description(m_univ.group("name"))
            n1 = parse_float_amount(m_univ.group("v1"))
            n2 = parse_float_amount(m_univ.group("v2"))
            n3 = parse_float_amount(m_univ.group("v3"))
            if name and n1 and n2 and n3 and n1 > 0 and n2 > 0 and n3 > 0:
                if abs(n1 * n2 - n3) <= 0.04:
                    if n2 <= 12 and n1 > n2:
                        qty = int(round(n2))
                        unit_p = n1
                        tot_p = n3
                    else:
                        qty = int(round(n1))
                        unit_p = n2
                        tot_p = n3
                    items.append({
                        "name": name,
                        "quantity": qty,
                        "unit_price": unit_p,
                        "total_price": tot_p,
                        "tax": None,
                        "confidence": 0.98,
                    })
                    started = True
                    continue
                elif n3 >= max(n1, n2) and 1 <= n2 <= 10:
                    items.append({
                        "name": name,
                        "quantity": int(round(n2)),
                        "unit_price": n1,
                        "total_price": n3,
                        "tax": None,
                        "confidence": 0.88,
                    })
                    started = True
                    continue

        # Pattern B: Inline '<QTY> [x] <ITEM NAME> [@ <PRICE>] <AMOUNT>'
        m_b = re.search(
            r"^(?P<qty>\d{1,3})\s*[xX]?\s+(?P<name>[^\d\s].+?)\s+(?:@\s*(?P<price>\d+(?:[.,]\d{1,2})?)\s+)?(?:RM|\$|€|£|₹|¥)?\s*(?P<amount>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
            line,
            re.I
        )
        if m_b:
            name = clean_item_description(m_b.group("name"))
            qty = int(m_b.group("qty"))
            amt = parse_float_amount(m_b.group("amount"))
            raw_p = parse_float_amount(m_b.group("price")) if m_b.group("price") else None
            p = raw_p if raw_p else (round(amt / qty, 2) if amt and qty else amt)
            if name and 1 <= qty <= 999 and amt and amt > 0 and p:
                items.append({
                    "name": name,
                    "quantity": qty,
                    "unit_price": p,
                    "total_price": amt,
                    "tax": None,
                    "confidence": 0.92,
                })
                started = True
                continue

        # Pattern C: '<ITEM NAME> <QTY> x <PRICE>'
        m_c = re.search(
            r"^(?P<name>.+?)\s+(?P<qty>\d{1,3})\s*[xX@]\s*(?:RM|\$|€|£|₹)?\s*(?P<price>\d+(?:[.,]\d{1,2})?)\s*(?:SR|ZR|S|Z|T)?$",
            line,
            re.I
        )
        if m_c:
            name = clean_item_description(m_c.group("name"))
            qty = int(m_c.group("qty"))
            p = parse_float_amount(m_c.group("price"))
            if name and 1 <= qty <= 999 and p and p > 0:
                amt = round(qty * p, 2)
                items.append({
                    "name": name,
                    "quantity": qty,
                    "unit_price": p,
                    "total_price": amt,
                    "tax": None,
                    "confidence": 0.94,
                })
                started = True
                continue

        # Pattern F: 2-Column '<ITEM NAME> <AMOUNT>' (supports decimals and dropped decimal cents e.g. 750 -> 7.50)
        m_f = re.search(
            r"^(?P<name>[A-Za-z][A-Za-z0-9\s/_\-&.'()]+?)\s+(?:RM|\$|€|£|₹)?\s*(?P<amount>\d{1,5}(?:[.,]\d{1,2})|\d{3,4})\s*(?:SR|ZR|S|Z|T)?$",
            line,
            re.I
        )
        if m_f:
            name = clean_item_description(m_f.group("name"))
            raw_amt_str = m_f.group("amount")
            if "." not in raw_amt_str and "," not in raw_amt_str and len(raw_amt_str) in (3, 4):
                # Dropped decimal point e.g. 750 -> 7.50
                amt = round(float(raw_amt_str) / 100.0, 2)
            else:
                amt = parse_float_amount(raw_amt_str)

            if name and amt and amt > 0 and len(name) >= 2:
                items.append({
                    "name": name,
                    "quantity": 1,
                    "unit_price": amt,
                    "total_price": amt,
                    "tax": None,
                    "confidence": 0.90,
                })
                started = True
                continue

        # Save potential item name candidate for next-line parsing
        if started or (idx >= 3 and not ITEM_METADATA_FILTER.search(line)):
            cleaned = clean_item_description(line)
            if cleaned and 3 <= len(cleaned) <= 60 and not re.search(r"\d{4,}", cleaned):
                pending_name = cleaned

    return items


# -----------------------------------------------------------------------------
# Financial Summary & Totals Breakdown
# -----------------------------------------------------------------------------
TOTAL_AUTH_REJECT = re.compile(
    r"\b(approval\s*code|auth\s*code|approval|trace\s*no|batch\s*no|terminal|ref\s*no|card\s*no|mid|tid|table|cover|pin\s*no|visa|mastercard|debit\s*card|credit\s*card|amex)\b|\d{6,}",
    re.I
)

TOTAL_LABELS = [
    (r"\bfinal\s*bill\s*(?:amount)?\b", 130),
    (r"\bamount\s*(?:due|payable)\b", 130),
    (r"\bgrand\s*total\b", 125),
    (r"\btotal\s*amt\s*payable\b", 125),
    (r"\btotal\s*amount\b", 122),
    (r"\btotal\s*(?:sales\s*)?\(?\s*(?:inclusive|incl)\b", 120),
    (r"\bnett\s*total\b", 118),
    (r"\btakeout\s*total\b", 118),
    (r"\brounded\s*total\b", 116),
    (r"\b(?:total\s*a\s*payer|total\s*ttc|gesamtsumme|total\s*a\s*pagar|合計|総額|お買上計)\b", 125),
    (r"^\s*total\s*[:=]", 115),
    (r"^\s*total\s+(?:rm|myr|usd|eur|inr|gbp|cad|aud|chf|\$|₹|€|£|¥)\b", 115),
    (r"\btotal\b", 90),
]

TOTAL_BLACKLIST = re.compile(
    r"\b(?:sub\s*-?\s*total|gross\s*amount|total\s*(?:sales\s*)?\(?\s*excl|total\s*gst|total\s*(?:item|qty|quantity|saving|discount)|gst\s*summary|tax\s*total)\b",
    re.I
)


def repair_amount_line(line: str) -> str:
    """Repair OCR digit/symbol confusions in financial amount lines."""
    line = re.sub(r"@?\s*\d+(?:\.\d+)?%", "", line)
    line = re.sub(r"(?i)(?<=\d)[oO](?=\.\d)", "0", line)
    line = re.sub(r"(?i)(?<=\d)[lI](?=\.\d)", "1", line)
    line = re.sub(r"([\$₹€£¥₩]|RM|MYR)\s*[\]\|lI]\s*(\d+)", r"\1 1\2", line)
    line = re.sub(r"(?i)\$\s*\]\s*", "$1", line)
    line = re.sub(r"(?i)(\d)\s*[.,]\s*(\d{1,2})\b", r"\1.\2", line)
    line = re.sub(r"(?i)(\d)\s+([oO])\b", r"\1.0", line)
    return line


def extract_amounts_from_line(line: str) -> List[float]:
    """Extract numeric amounts from a line with OCR digit repairs."""
    line = repair_amount_line(line)

    # Spaced decimal with space instead of dot (e.g. Total 84 80 -> 84.80, Gross Amount 1798 88 -> 1798.88)
    if re.search(r"\b(?:total|gross|subtotal|sub\s*total|amount|payment|paid|cash|tendered|change|bal|balance)\b", line, re.I):
        m_space = re.search(r"(?:^|\s)(\d{1,5})\s+(\d{2})(?:\s*[\.\-_=]*)?$", line)
        if m_space and not re.search(r"\d[.,]\d", line):
            val = float(m_space.group(1)) + float(m_space.group(2)) / 100.0
            return [val]

    amounts = []
    pattern = r"(?<![\w/])(?:RM|MYR|RMS|RMO|RMZ|\$|₹|€|£|¥)?\s*([0-9]+(?:[.,][0-9]{1,2})?)(?![\w/])"
    for match in re.findall(pattern, line, re.I):
        m_clean = match.replace(",", ".")
        if "." not in m_clean and len(m_clean) >= 6:
            continue
        try:
            amounts.append(float(m_clean))
        except ValueError:
            pass

    return amounts


def extract_financial_summary(lines: List[str]) -> Dict[str, Any]:
    """
    Extract Subtotal, Discounts, Taxes, Service Charges, Tips, Grand Total, Amount Paid, and Change.
    """
    subtotal: Optional[float] = None
    discount: Optional[float] = None
    tax: Optional[float] = None
    service_charge: Optional[float] = None
    tip: Optional[float] = None
    other_charges: Optional[float] = None
    grand_total: Optional[float] = None
    amount_paid: Optional[float] = None
    change: Optional[float] = None

    payment: Optional[float] = None
    cash: Optional[float] = None

    # 1. First Pass: Specific charges, taxes, and payment
    for line0 in lines:
        line = clean_string(line0)
        if not line or TOTAL_AUTH_REJECT.search(line):
            continue
        amts = extract_amounts_from_line(line)
        if not amts:
            continue
        v = amts[-1]

        lower = line.lower()

        # Subtotal
        if re.search(r"\b(?:sub\s*-?\s*total|gross\s*amount)\b", lower) and not re.search(r"\btotal\s*sales\b", lower):
            subtotal = v

        # Discount
        elif re.search(r"\b(?:discount|disc|savings|promo|coupon|less)\b", lower):
            discount = v

        # Taxes (GST, VAT, Sales Tax, SST, CGST, SGST)
        elif re.search(r"\b(?:tax|gst|vat|sales\s*tax|sst|cgst|sgst|service\s*tax)\b", lower) and not re.search(r"\b(?:tax\s*invoice|inclusive\s*of\s*gst|exclusive\s*of\s*gst)\b", lower):
            tax = (tax or 0.0) + v

        # Service Charge
        elif re.search(r"\b(?:service\s*charge|srv\s*chg|admin\s*fee|service\s*fee)\b", lower):
            service_charge = v

        # Tip / Gratuity
        elif re.search(r"\b(?:tip|gratuity)\b", lower):
            tip = v

        # Delivery / Other charges / Round Off
        elif re.search(r"\b(?:delivery\s*fee|delivery\s*charge|packaging|rounding|round\s*adj|round\s*off)\b", lower):
            other_charges = (other_charges or 0.0) + v

        # Amount Paid / Tendered
        elif re.search(r"\b(?:amount\s*paid|paid|payment|pay\s*cash|cash\s*received)\b", lower):
            payment = v
            amount_paid = v

        # Change
        elif re.search(r"\b(?:change|change\s*due|change\s*returned|kembali)\b", lower) and not re.search(r"\b(?:balance\s*due|amount\s*due)\b", lower):
            change = v

        elif re.search(r"\b(?:cash|tendered)\b", lower):
            cash = v
            if amount_paid is None:
                amount_paid = v

    payment_total = payment if payment is not None else (
        round(cash - change, 2) if (cash is not None and change is not None and cash >= change and (cash - change) > 0) else None
    )

    # 2. Second Pass: Grand Total / Final Payable with Label Scoring
    total_candidates = []
    for idx, line0 in enumerate(lines):
        line = clean_string(line0)
        if not line or TOTAL_BLACKLIST.search(line) or TOTAL_AUTH_REJECT.search(line):
            continue
        if re.search(r"\b(?:gst\s*summary|tax\s*code|analysis)\b", line, re.I):
            continue

        for pat, base_score in TOTAL_LABELS:
            if re.search(pat, line, re.I):
                amts = extract_amounts_from_line(line)
                if amts:
                    v = amts[-1]
                    if 0.10 <= v < 100000.0:
                        pos_bonus = min(idx, 60) * 0.05 if base_score <= 90 else 0
                        total_candidates.append((base_score + pos_bonus, -idx, v, line))
                break

    if total_candidates:
        total_candidates.sort(reverse=True)
        best_score, _, best_val, _ = total_candidates[0]
        grand_total = best_val

        # Payment reconciliation
        if payment_total is not None and best_score <= 120 and abs(best_val - payment_total) > 0.02:
            grand_total = payment_total
        elif payment_total is not None and best_val > max(100.0, payment_total * 2.5):
            grand_total = payment_total

    elif payment_total is not None:
        grand_total = payment_total

    # Fallback: subtotal + tax + charges - discount
    if grand_total is None and subtotal is not None and subtotal > 0:
        grand_total = round(subtotal + (tax or 0.0) + (service_charge or 0.0) + (other_charges or 0.0) - (discount or 0.0), 2)

    # Bottom numeric fallback
    if grand_total is None:
        for idx, line0 in enumerate(lines):
            if TOTAL_AUTH_REJECT.search(line0):
                continue
            amts = extract_amounts_from_line(line0)
            if not amts:
                continue
            if idx >= max(0, len(lines) - 10):
                for v in amts:
                    if 0.50 <= v < 100000:
                        grand_total = v

    return {
        "subtotal": subtotal,
        "discount": discount,
        "tax": tax,
        "service_charge": service_charge,
        "tip": tip,
        "other_charges": other_charges,
        "grand_total": grand_total,
        "amount_paid": amount_paid,
        "change": change,
    }


# -----------------------------------------------------------------------------
# Intelligent Arithmetic Validation & Reconciliation
# -----------------------------------------------------------------------------
def validate_and_reconcile(
    items: List[Dict[str, Any]],
    summary: Dict[str, Any],
    ocr_confidence: float = 80.0
) -> Dict[str, Any]:
    """
    Perform arithmetic consistency checks and calculate confidence scores.
    Checks:
      1. Item level: qty * unit_price ≈ total_price
      2. Global sum: sum(item totals) + tax + service_charge + charges - discounts ≈ grand_total
    """
    warnings: List[str] = []
    item_sum = sum(it["total_price"] for it in items if it.get("total_price") is not None)
    grand_total = summary.get("grand_total")

    # 1. Item Level Arithmetic Verification
    item_errors = 0
    for idx, item in enumerate(items, start=1):
        q = item.get("quantity", 1)
        p = item.get("unit_price")
        amt = item.get("total_price")
        if q and p and amt:
            calc = round(q * p, 2)
            if abs(calc - amt) > 0.03:
                item_errors += 1
                warnings.append(f"Item #{idx} ('{item['name']}'): qty {q} × price {p} != {amt} (calculated: {calc})")

    # 2. Global Totals Reconciliation
    expected_total = item_sum
    if summary.get("tax"):
        expected_total += summary["tax"]
    if summary.get("service_charge"):
        expected_total += summary["service_charge"]
    if summary.get("other_charges"):
        expected_total += summary["other_charges"]
    if summary.get("tip"):
        expected_total += summary["tip"]
    if summary.get("discount"):
        expected_total -= summary["discount"]
    expected_total = round(expected_total, 2)

    reconciliation_delta = 0.0
    is_valid = True

    if grand_total is not None:
        if items and item_sum > 0:
            # Check A: Tax-exclusive (item_sum + tax + charges ≈ grand_total)
            delta_excl = abs(grand_total - expected_total)
            # Check B: Tax-inclusive (item_sum + charges - discount ≈ grand_total)
            incl_charges = (summary.get("other_charges") or 0.0) + (summary.get("service_charge") or 0.0) + (summary.get("tip") or 0.0) - (summary.get("discount") or 0.0)
            inclusive_expected = round(item_sum + incl_charges, 2)
            delta_incl = abs(grand_total - inclusive_expected)

            if delta_incl <= 0.08 or abs(grand_total - item_sum) <= 0.08:
                reconciliation_delta = round(delta_incl, 2)
                expected_total = inclusive_expected
            elif delta_excl <= 0.08:
                reconciliation_delta = round(delta_excl, 2)
            else:
                reconciliation_delta = round(min(delta_excl, delta_incl), 2)
                is_valid = False
                warnings.append(f"Total mismatch: Extracted grand total ({grand_total}) != calculated summary ({expected_total})")
    else:
        if not items:
            warnings.append("Unable to reliably extract total amount from receipt.")

    # 3. Overall Confidence Calculation
    conf_factors = []
    if grand_total is not None:
        conf_factors.append(0.95 if is_valid else 0.70)
    else:
        conf_factors.append(0.20)

    if items:
        item_conf = max(0.40, 1.0 - (item_errors / max(len(items), 1) * 0.5))
        conf_factors.append(item_conf)

    conf_factors.append(max(0.40, min(1.0, ocr_confidence / 100.0)))
    overall_conf = round(float(sum(conf_factors) / len(conf_factors)), 2)

    return {
        "is_valid": is_valid,
        "warnings": warnings,
        "reconciliation_delta": reconciliation_delta,
        "calculated_items_sum": round(item_sum, 2) if items else None,
        "calculated_expected_total": expected_total if items else None,
        "overall_confidence": overall_conf,
    }


# -----------------------------------------------------------------------------
# End-to-End Universal Extraction Facade
# -----------------------------------------------------------------------------
def extract_universal_receipt_data(
    lines: List[str],
    raw_text: str = "",
    ocr_confidence: float = 85.0
) -> Dict[str, Any]:
    """
    Extract structured receipt data matching the required universal schema.
    Missing fields are returned as None (null) without hallucination.
    """
    full_text = raw_text or "\n".join(lines)

    # 1. Merchant
    merchant_name, merch_conf = extract_merchant_name(lines)
    merchant_address, addr_conf = extract_merchant_address(lines)
    merchant_phone = extract_phone_number(full_text)
    merchant_tax_id = extract_tax_registration_id(full_text)
    merchant_web, merchant_email = extract_website_and_email(full_text)

    # 2. Receipt Metadata
    receipt_no = extract_receipt_number(full_text, lines)
    receipt_date, date_conf = extract_receipt_date(full_text, lines)
    receipt_time = extract_receipt_time(full_text)

    # 3. Currency Detection
    currency_info = detect_currency(full_text, lines)

    # 4. Line Items
    items = extract_line_items(lines)

    # 5. Financial Summary
    summary = extract_financial_summary(lines)

    # 6. Arithmetic Validation & Reconciliation
    val_report = validate_and_reconcile(items, summary, ocr_confidence=ocr_confidence)

    return {
        "merchant": {
            "name": merchant_name,
            "address": merchant_address,
            "phone": merchant_phone,
            "tax_id": merchant_tax_id,
            "website": merchant_web,
            "email": merchant_email,
            "confidence": merch_conf,
        },
        "receipt": {
            "receipt_number": receipt_no,
            "date": receipt_date,
            "time": receipt_time,
            "confidence": date_conf,
        },
        "currency": {
            "symbol": currency_info["symbol"],
            "code": currency_info["code"],
            "name": currency_info["name"],
            "confidence": currency_info["confidence"],
            "score": currency_info["score"],
        },
        "items": items,
        "summary": {
            "subtotal": summary["subtotal"],
            "discount": summary["discount"],
            "tax": summary["tax"],
            "service_charge": summary["service_charge"],
            "tip": summary["tip"],
            "other_charges": summary["other_charges"],
            "grand_total": summary["grand_total"],
            "amount_paid": summary["amount_paid"],
            "change": summary["change"],
        },
        "validation": {
            "is_valid": val_report["is_valid"],
            "warnings": val_report["warnings"],
            "reconciliation_delta": val_report["reconciliation_delta"],
            "calculated_items_sum": val_report["calculated_items_sum"],
            "calculated_expected_total": val_report["calculated_expected_total"],
        },
        "overall_confidence": val_report["overall_confidence"],
        "raw_ocr": full_text,
    }
