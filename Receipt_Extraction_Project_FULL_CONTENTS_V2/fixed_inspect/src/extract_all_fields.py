import os
import re
import csv
import difflib
import calendar
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OCR_DIR = PROJECT_ROOT / "outputs" / "ocr_text"

OUTPUT_FILE = PROJECT_ROOT / "outputs" / "receipt_extracted.csv"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clean_text(value):
    """Clean extra spaces from extracted text."""
    if not value:
        return ""
    value = str(value)
    value = value.replace("\t", " ")
    value = value.replace("\r", " ")
    value = value.replace("\n", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def normalize_amount(value):
    """Normalize OCR amount such as 436,20 -> 436.20."""
    if not value:
        return ""
    value = str(value).strip()
    if "," in value and "." not in value:
        value = value.replace(",", ".")
    return value


def extract_amounts(text):
    pattern = r"(?<![\w/])(?:RM\s*)?([0-9]+(?:[.,][0-9]{1,2})?)(?![\w/])"
    matches = re.findall(pattern, text, re.IGNORECASE)
    return [normalize_amount(x) for x in matches]


# ============================================================
# COMPANY EXTRACTION V4
# ============================================================

COMPANY_IGNORE = [
    "receipt", "invoice", "tax invoice", "simplified tax invoice", "cashier",
    "sales person", "salesperson", "customer", "bill to", "ship to", "address",
    "tel", "telephone", "fax", "email", "gst", "payment", "visa", "mastercard",
    "credit card", "debit card", "date", "invoice no", "invoice number", "invoice #",
    "description", "qty", "quantity", "price", "amount", "subtotal", "total", "change",
    "cash", "received", "thank you", "thankyou", "roc no", "company reg", "gst no",
    "gst id", "tax id", "tax code", "item", "terms", "goods sold", "copy"
]

COMPANY_ADDRESS_WORDS = [
    "jalan", "jln", "taman", "road", "street", "st.", "avenue", "ave", "lane",
    "no.", "lot", "bandar", "masai", "johor", "selangor", "kuala", "pahang",
    "penang", "perak", "melaka", "kedah", "negeri", "postcode", "poskod", "km",
    "level", "floor", "plaza", "uptown", "kampung", "kg", "riverwalk", "batu"
]

COMPANY_WORDS = [
    "sdn", "bhd", "berhad", "enterprise", "trading", "marketing", "company",
    "co.", "ltd", "limited", "industries", "industrial", "corporation", "corp",
    "holding", "holdings", "group", "gallery", "restaurant", "restoran", "cafe",
    "hotel", "pharmacy", "mart", "store", "food", "bakery", "shop", "supermarket",
    "hardware", "automotive", "technology", "technologies", "services", "service",
    "solutions", "clinic", "dental", "salon", "beauty", "optical", "electronics",
    "furniture", "printing", "construction", "engineering", "logistics", "transport",
    "agency", "center", "centre", "stationery", "kopitiam", "kedai", "pasar",
    "petron", "aeon", "oldtown", "econsave", "shell", "secure", "popular", "premio"
]


def clean_company(v):
    v = clean_text(v)
    v = v.strip(" -:;,.|~")
    v = re.sub(r"\s*\(\s*(?:co\.?\s*no\.?|roc\s*no\.?|reg\s*no\.?)?\s*[0-9]{5,10}\s*[-~/ ]\s*[-~]?[A-Z0-9]{1,4}\s*\)\s*$", "", v, flags=re.I)
    v = re.sub(r"\s*\((?:company|roc|reg|registration)\s*(?:no\.?\s*)?[A-Z0-9]{2,12}\s*[-/~]\s*[-~]?[A-Z0-9]{1,6}\)\s*$", "", v, flags=re.I)
    v = re.sub(r"\s*\([0-9]{5,10}[A-Z]\)\s*$", "", v)
    v = re.sub(r"\s*\b[0-9]{5,10}[A-Z]\b\s*$", "", v)
    return v.strip(" -:;,.|~")


def _company_candidate_lines(lines):
    candidates = []
    for index, original_line in enumerate(lines[:30]):
        line = clean_company(original_line)
        if not line or len(line) < 4 or len(line) > 90:
            continue
        lower = line.lower()
        if any(phrase in lower for phrase in COMPANY_IGNORE):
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
        letters = sum(c.isalpha() for c in line)
        digits = sum(c.isdigit() for c in line)
        if letters < 3 or digits > letters:
            continue
        score = [8, 7, 6, 5, 3, 3, 1, 1, 1, 1, 1][min(index, 10)]
        for word in COMPANY_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", lower):
                score += 5
        if re.search(r"\b(sdn\.?\s*bhd\.?|berhad)\b", lower):
            score += 8
        if re.search(r"\b(enterprise|trading|marketing|corporation|holdings?|industries)\b", lower):
            score += 3
        if letters / max(len(line), 1) >= 0.8:
            score += 2
        elif letters / max(len(line), 1) >= 0.65:
            score += 1
        if len(line.split()) == 1:
            score -= 1
        candidates.append((score, index, line))
    candidates.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    return candidates


def _weak_company(v):
    n = _company_normalize_for_similarity(v)
    return n in {"SDN BHD", "BHD", "BERHAD", "ENTERPRISE", "TRADING", "SECURE", "CORPORA", "TION S B", "CO M SDN BHD", "CO (M) SDN BHD"} or len(n.split()) <= 1


def extract_company(lines):
    c = _company_candidate_lines(lines)
    if not c:
        return ""
    raw = clean_company(c[0][2])
    if not _weak_company(raw):
        return raw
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
                        return clean_company(joined)
                    return clean_company(suffix_line if len(suffix_line.split()) > 1 else joined)
    return raw


def _company_normalize_for_similarity(v):
    v = clean_company(v).upper()
    v = re.sub(r"[^A-Z0-9]+", " ", v)
    return re.sub(r"\s+", " ", v).strip()


def build_company_templates(base_candidates):
    from collections import Counter
    return [(v, _company_normalize_for_similarity(v), n) for v, n in Counter(clean_company(x) for x in base_candidates if x).most_common() if n >= 2]


def canonicalize_company(value, templates):
    value = clean_company(value)
    if not value:
        return ""
    n = _company_normalize_for_similarity(value)
    best = value
    bs = 0
    for t, tn, count in templates:
        sim = difflib.SequenceMatcher(None, n, tn).ratio()
        if sim >= 0.86 and sim > bs:
            bs = sim
            best = t
    return clean_company(best)


# ============================================================
# DATE EXTRACTION V4
# ============================================================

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


def extract_date(text):
    month_map = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
    month_map.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})

    def scan(lines, label_only=False):
        numeric_slash = re.compile(r"(?<!\d)(\d{1,2})\s*([/\-.\s])\s*(\d{1,2})\s*[/\-.\s]\s*(\d{2,4})(?!\d)")
        numeric_ymd = re.compile(r"(?<!\d)(\d{4})\s*([/\-.])\s*(\d{1,2})\s*\2\s*(\d{1,2})(?!\d)")
        word_dmy = re.compile(r"(?<!\d)(\d{1,2})\s*[/\-.\s]+\s*([A-Za-z]{3,9})\.?\s*[/\-.\s]+\s*(\d{2,4})(?!\d)", re.I)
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
                    if 1 <= v1 <= 31 and 1 <= v2 <= 12:
                        cand.append((100 + (50 if label else 0) + (20 if has_time else 0) - (idx * 0.1), idx, f"{v1:02d}/{v2:02d}/{y:04d}"))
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
    first = scan(lines[:35])
    if first:
        return first
    return scan(lines, label_only=True) or scan(lines)


# ============================================================
# ADDRESS EXTRACTION V4
# ============================================================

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
    r"|ST\."
    r"|AVENUE"
    r"|AVE"
    r"|LANE"
    r"|BLDG"
    r"|BUILDING"
    r"|BLOCK"
    r"|SUITE|LEVEL|FLOOR|KM|PLAZA|RIVERWALK|KAMPUNG|KG|BATU\s*\d+"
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
    r"|DATE"
    r"|CASHIER"
    r"|SALESPERSON"
    r"|SALES\s+PERSON"
    r"|PAYMENT"
    r"|GST"
    r"|TOTAL"
    r"|DESCRIPTION"
    r"|QTY"
    r"|QUANTITY"
    r"|PRICE"
    r"|AMOUNT|TAXINVOICE|INVOICE"
    r")\b",
    re.IGNORECASE
)

LOCATION_WORDS = [
    "jalan", "jln", "road", "rd", "street", "st.", "avenue", "ave", "lane",
    "taman", "bandar", "kuala", "johor", "selangor", "pahang", "penang",
    "perak", "kedah", "melaka", "negeri", "masai", "klang", "shah alam",
    "petaling", "putrajaya", "malaysia", "km", "level", "floor", "plaza",
    "riverwalk", "kampung", "kg", "sri", "batu", "sg buloh", "damansara"
]


def extract_address(lines):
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

        if re.search(r"\b(qty|quantity|price|amount|subtotal|total|gst)\b", lower):
            break

        line = re.sub(r"\s*(?:\|\s*)?(?:T:|TEL:|FAX:|TEL/FAX:|EMAIL:|TEL\s*:|FAX\s*:)\s*[\d\s\-/|+().]+$", "", line, flags=re.I)
        address_lines.append(line)

        if len(address_lines) >= 4:
            break

    if not address_lines:
        return ""

    address = " ".join(address_lines)
    address = re.sub(r"\s*(?:\|\s*)?(?:T:|TEL:|FAX:|TEL/FAX:|EMAIL:|TEL\s*:|FAX\s*:)\s*[\d\s\-/|+().]+$", "", address, flags=re.I)
    address = re.sub(r"(,\s*Malaysia)\s+[A-Z\s]{4,}$", r"\1", address, flags=re.I)
    address = re.sub(r"\s*\(?\s*(?:G[S8][T1!]|TAX)\s*(?:ID|NO|REG)[^)]*\)?\s*$", "", address, flags=re.I)
    return clean_text(address).strip(" -:;,.|")


# ============================================================
# TOTAL EXTRACTION V4
# ============================================================

TOTAL_AUTH_IGNORE = re.compile(
    r"\b(approval\s*code|auth\s*code|approval|trace\s*no|batch\s*no|terminal|ref\s*no|card\s*no|mid|tid|table|cover|pin\s*no|visa|mastercard|debit\s*card|credit\s*card|amex)\b|\d{6,}",
    re.I
)


def extract_total(lines):
    amount_pattern = r"(?<![\w/])(?:RM|MYR|RMS|RMO|RMZ|\$|₹)?\s*([0-9]+(?:[.,][0-9]{1,2})?)(?![\w/])"

    def repair(line):
        line = re.sub(r"@?\s*\d+(?:\.\d+)?%", "", line)
        line = re.sub(r"(?i)(?<=\d)[oO](?=\.\d)", "0", line)
        line = re.sub(r"(?i)(?<=\d)[lI](?=\.\d)", "1", line)
        line = re.sub(r"([\$₹€£]|RM|MYR)\s*[\]\|lI]\s*(\d+)", r"\1 1\2", line)
        line = re.sub(r"(?i)\$\s*\]\s*", "$1", line)
        line = re.sub(r"(?i)(\d)\s*[.,]\s*(\d{1,2})\b", r"\1.\2", line)
        line = re.sub(r"(?i)(\d)\s+([oO])\b", r"\1.0", line)
        return line

    def vals(line):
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

    def last_value(line):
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


# ============================================================
# RUN EXTRACTION OVER ALL FILES
# ============================================================

def process_all():
    text_files = [f for f in os.listdir(OCR_DIR) if f.lower().endswith(".txt")]
    text_files.sort()

    print("=" * 60)
    print("STARTING FIELD EXTRACTION V4")
    print("=" * 60)
    print("Total OCR files:", len(text_files))

    ocr_records = []
    base_company_candidates = []

    # PASS 1: Read all OCR files and extract raw company candidates
    for filename in text_files:
        file_path = os.path.join(OCR_DIR, filename)
        with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
            text = file.read()
        lines = text.splitlines()
        raw_company = clean_company(extract_company(lines))
        ocr_records.append((filename, text, lines, raw_company))
        base_company_candidates.append(raw_company)

    company_templates = build_company_templates(base_company_candidates)
    print("Repeated OCR company templates:", len(company_templates))

    # PASS 2: Extract every field with canonicalized companies and optimized modules
    rows = []
    for i, (filename, text, lines, raw_company) in enumerate(ocr_records, start=1):
        company = canonicalize_company(raw_company, company_templates)
        date = extract_date(text)
        address = extract_address(lines)
        total = extract_total(lines)

        rows.append({
            "image": filename.replace(".txt", ".jpg"),
            "company": company,
            "date": date,
            "address": address,
            "total": total,
        })

    os.makedirs(str(PROJECT_ROOT / "outputs"), exist_ok=True)
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as file:
        fieldnames = ["image", "company", "date", "address", "total"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 60)
    print("FIELD EXTRACTION COMPLETED")
    print("=" * 60)
    print(f"Total receipts: {len(rows)}")
    print(f"Saved to: {OUTPUT_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    process_all()