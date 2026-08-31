"""
currency_detector.py — Multi-Currency Detection & Contextual Disambiguation Engine
===================================================================================
Automatically identifies currency symbol, ISO 4217 code, and currency name from receipt text,
symbols, tax nomenclature, phone codes, and merchant address context.
"""

import re
from typing import Any, Dict, List, Optional, Tuple


# Currency database with symbols, ISO codes, names, and indicator keywords
CURRENCY_DATABASE: Dict[str, Dict[str, Any]] = {
    "INR": {
        "symbol": "₹",
        "code": "INR",
        "name": "Indian Rupee",
        "symbols": ["₹", "rs", "rs.", "inr", "rupees", "rupee", "paisa"],
        "tax_keywords": ["gstin", "cgst", "sgst", "igst", "pan no", "tin no"],
        "phone_prefix": ["+91", "091"],
        "locations": [
            "india", "delhi", "mumbai", "bangalore", "bengaluru", "chennai", "hyderabad",
            "kolkata", "pune", "ahmedabad", "gurgaon", "noida", "karnataka", "maharashtra",
            "tamil nadu", "gujarat", "kerala", "punjab", "haryana", "rajasthan"
        ],
    },
    "USD": {
        "symbol": "$",
        "code": "USD",
        "name": "US Dollar",
        "symbols": ["$", "usd", "us$", "dollars", "cents"],
        "tax_keywords": ["sales tax", "state tax", "city tax", "ein", "tax id"],
        "phone_prefix": ["+1"],
        "locations": [
            "usa", "united states", "california", "texas", "florida", "new york", "illinois",
            "pennsylvania", "ohio", "georgia", "washington", "north carolina", "michigan",
            "ca ", "ny ", "tx ", "fl ", "wa ", "il ", "pa ", "ga ", "nc ", "walmart", "target", "costco"
        ],
    },
    "EUR": {
        "symbol": "€",
        "code": "EUR",
        "name": "Euro",
        "symbols": ["€", "eur", "euro", "euros", "ct"],
        "tax_keywords": ["vat", "tva", "iva", "mwst", "ust", "btw", "nif", "cif"],
        "phone_prefix": ["+33", "+49", "+39", "+34", "+31", "+32", "+43", "+353", "+351", "+30"],
        "locations": [
            "europe", "france", "germany", "italy", "spain", "netherlands", "belgium",
            "austria", "ireland", "portugal", "greece", "paris", "berlin", "rome", "madrid", "amsterdam"
        ],
    },
    "GBP": {
        "symbol": "£",
        "code": "GBP",
        "name": "British Pound",
        "symbols": ["£", "gbp", "pound", "pounds", "pence", "sterling"],
        "tax_keywords": ["vat reg", "vat no", "vat number"],
        "phone_prefix": ["+44"],
        "locations": [
            "uk", "united kingdom", "great britain", "england", "scotland", "wales", "london",
            "manchester", "birmingham", "leeds", "glasgow", "edinburgh", "bristol", "liverpool"
        ],
    },
    "JPY": {
        "symbol": "¥",
        "code": "JPY",
        "name": "Japanese Yen",
        "symbols": ["¥", "jpy", "yen", "円", "消費税"],
        "tax_keywords": ["消費税", "内税", "外税", "登録番号"],
        "phone_prefix": ["+81"],
        "locations": ["japan", "tokyo", "osaka", "kyoto", "yokohama", "nagoya", "sapporo", "fukuoka"],
    },
    "CNY": {
        "symbol": "¥",
        "code": "CNY",
        "name": "Chinese Yuan",
        "symbols": ["¥", "cny", "rmb", "元", "圆", "人民币"],
        "tax_keywords": ["增值税", "发票", "税控码"],
        "phone_prefix": ["+86"],
        "locations": ["china", "beijing", "shanghai", "guangzhou", "shenzhen", "chengdu", "hangzhou"],
    },
    "KRW": {
        "symbol": "₩",
        "code": "KRW",
        "name": "South Korean Won",
        "symbols": ["₩", "krw", "won", "원"],
        "tax_keywords": ["부가세", "사업자등록번호", "과세"],
        "phone_prefix": ["+82"],
        "locations": ["korea", "south korea", "seoul", "busan", "incheon", "daegu", "daejeon"],
    },
    "AED": {
        "symbol": "AED",
        "code": "AED",
        "name": "UAE Dirham",
        "symbols": ["aed", "د.إ", "dhs", "dirham", "dirhams"],
        "tax_keywords": ["trn", "tax registration number", "vat 5%"],
        "phone_prefix": ["+971"],
        "locations": ["uae", "united arab emirates", "dubai", "abu dhabi", "sharjah", "ajman"],
    },
    "SAR": {
        "symbol": "SAR",
        "code": "SAR",
        "name": "Saudi Riyal",
        "symbols": ["sar", "﷼", "riyal", "riyals", "ر.س"],
        "tax_keywords": ["vat", "zatca", "tax invoice", "الضريبة"],
        "phone_prefix": ["+966"],
        "locations": ["saudi arabia", "riyadh", "jeddah", "mecca", "medina", "dammam", "khobar"],
    },
    "CAD": {
        "symbol": "CAD $",
        "code": "CAD",
        "name": "Canadian Dollar",
        "symbols": ["cad", "c$", "ca$", "cad$"],
        "tax_keywords": ["hst", "pst", "gst/hst", "tps", "tvq", "business number"],
        "phone_prefix": ["+1"],
        "locations": [
            "canada", "toronto", "vancouver", "montreal", "calgary", "ottawa", "ontario",
            "british columbia", "quebec", "alberta", "on ", "bc ", "qc ", "ab "
        ],
    },
    "AUD": {
        "symbol": "AUD $",
        "code": "AUD",
        "name": "Australian Dollar",
        "symbols": ["aud", "a$", "au$", "aud$"],
        "tax_keywords": ["abn", "acn", "gst 10%", "tax invoice"],
        "phone_prefix": ["+61"],
        "locations": [
            "australia", "sydney", "melbourne", "brisbane", "perth", "adelaide",
            "nsw", "vic", "qld", "wa", "sa", "tas", "act"
        ],
    },
    "CHF": {
        "symbol": "CHF",
        "code": "CHF",
        "name": "Swiss Franc",
        "symbols": ["chf", "sfr", "fr.", "franken"],
        "tax_keywords": ["mws", "mwst", "tva", "iva"],
        "phone_prefix": ["+41"],
        "locations": ["switzerland", "zurich", "geneva", "basel", "bern", "lausanne"],
    },
    "SGD": {
        "symbol": "SGD $",
        "code": "SGD",
        "name": "Singapore Dollar",
        "symbols": ["sgd", "s$", "singapore dollar"],
        "tax_keywords": ["gst reg no", "gst 7%", "gst 8%", "gst 9%", "uen"],
        "phone_prefix": ["+65"],
        "locations": ["singapore", "orchard", "marina bay", "jurong", "changi", "tampines"],
    },
    "MYR": {
        "symbol": "RM",
        "code": "MYR",
        "name": "Malaysian Ringgit",
        "symbols": ["rm", "myr", "ringgit", "sen", "rms", "rmo", "rmz"],
        "tax_keywords": ["gst id", "gst no", "gst reg", "sst id", "sst no", "roc no", "co no", "sdn bhd", "berhad"],
        "phone_prefix": ["+60", "03-", "07-", "04-", "05-", "06-", "088-", "082-"],
        "locations": [
            "malaysia", "kuala lumpur", "johor", "selangor", "penang", "perak", "pahang", "melaka",
            "kedah", "negeri sembilan", "kelantan", "terengganu", "sabah", "sarawak", "jalan", "jln",
            "taman", "bandar", "petaling jaya", "shah alam", "klang", "masai", "skudai"
        ],
    },
}


def detect_currency(raw_text: str, lines: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Detect the receipt currency using multi-stage contextual scoring.
    Returns:
        {
            "symbol": "$",
            "code": "USD",
            "name": "US Dollar",
            "confidence": "high" | "medium" | "low",
            "score": float (0.0 to 1.0)
        }
    """
    full_text = (raw_text or "\n".join(lines or [])).lower()

    scores: Dict[str, float] = {code: 0.0 for code in CURRENCY_DATABASE}

    # 1. Direct symbol / code matching
    for code, info in CURRENCY_DATABASE.items():
        # Specific ISO code match (e.g. 'USD', 'EUR', 'INR', 'RM', 'MYR')
        for sym in info["symbols"]:
            if len(sym) == 1:
                # Single character symbols like '$', '€', '£', '₹', '¥', '₩'
                count = full_text.count(sym)
                if count > 0:
                    scores[code] += min(count * 8.0, 40.0)
            else:
                # Word-level symbols like 'RM', 'USD', 'EUR', 'RS', 'CHF'
                pat = rf"\b{re.escape(sym)}\b"
                matches = len(re.findall(pat, full_text, re.I))
                if matches > 0:
                    scores[code] += min(matches * 15.0, 60.0)

        # Tax nomenclature (e.g. GSTIN -> INR, ABN -> AUD, VAT -> EUR/GBP, SST -> MYR)
        for tax_kw in info["tax_keywords"]:
            if tax_kw in full_text:
                scores[code] += 12.0

        # Phone numbers / international prefixes
        for phone in info["phone_prefix"]:
            if phone in full_text:
                scores[code] += 15.0

        # Geographic locations & addresses
        for loc in info["locations"]:
            if loc in full_text:
                scores[code] += 6.0

    # 2. Ambiguity resolution for '$' (USD vs CAD vs AUD vs SGD)
    if "$" in full_text:
        has_specific = (
            scores["CAD"] > 20.0 or scores["AUD"] > 20.0 or scores["SGD"] > 20.0
        )
        if not has_specific:
            scores["USD"] += 15.0

    # 3. Ambiguity resolution for '¥' (JPY vs CNY)
    if "¥" in full_text:
        if any(w in full_text for w in ["japan", "tokyo", "osaka", "yen", "円"]):
            scores["JPY"] += 25.0
        elif any(w in full_text for w in ["china", "beijing", "shanghai", "rmb", "元"]):
            scores["CNY"] += 25.0
        else:
            scores["JPY"] += 10.0

    # Determine best candidate
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_code, best_score = sorted_scores[0]

    if best_score >= 35.0:
        conf_label = "high"
        norm_score = min(0.99, 0.75 + (best_score / 150.0))
    elif best_score >= 12.0:
        conf_label = "medium"
        norm_score = min(0.85, 0.50 + (best_score / 100.0))
    elif best_score > 0.0:
        conf_label = "low"
        norm_score = 0.45
    else:
        # Default fallback: Unknown / Low confidence (No dangerous assumption)
        return {
            "symbol": "",
            "code": "UNKNOWN",
            "name": "Undetermined Currency",
            "confidence": "low",
            "score": 0.0,
        }

    meta = CURRENCY_DATABASE[best_code]
    return {
        "symbol": meta["symbol"],
        "code": meta["code"],
        "name": meta["name"],
        "confidence": conf_label,
        "score": round(norm_score, 2),
    }
