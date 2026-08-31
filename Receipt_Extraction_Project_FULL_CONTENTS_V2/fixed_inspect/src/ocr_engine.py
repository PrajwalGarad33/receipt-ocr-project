"""
ocr_engine.py — Spatial Multi-Pass OCR Engine with Error Correction & Layout Clustering
========================================================================================
Preserves 2D bounding boxes, extracts word-level confidences, clusters multi-column
horizontal lines, and repairs OCR noise and digit confusions.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import pytesseract
from pytesseract import Output


# -----------------------------------------------------------------------------
# Tesseract Path Configuration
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
# OCR Line & Text Repair Rules
# -----------------------------------------------------------------------------
def clean_whitespace(text: Optional[str]) -> str:
    """Normalize tabs, carriage returns, and extra whitespace."""
    if not text:
        return ""
    text = str(text).replace("\t", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", text).strip()


def repair_ocr_line(line: str) -> str:
    """
    Repair OCR transcription errors:
      - Clean table grid delimiter noise (| ] [ } { ~ ! *).
      - Repair numbers with comma as decimal (1,000 -> 1.000).
      - Detach currency symbols from words/numbers.
      - Repair spaced decimal points (e.g. '82 . 46' -> '82.46').
      - Repair bracket / pipe mistaken for digit 1.
    """
    if not line:
        return ""

    # Replace table vertical bars and bracket delimiters with space
    line = re.sub(r"[|\]\[}{)(~*!‘'`´«»]+", " ", line)

    # Repair numbers with comma as decimal separator (e.g. 1,000 -> 1.000, 12,006 -> 12.006)
    line = re.sub(r"(?<=\d),(?=\d{3}\b)", ".", line)
    line = re.sub(r"(?<=\d),(?=\d{2}\b)", ".", line)

    # Repair spaced thousands in amounts (e.g. 1 799.00 -> 1799.00, 1 798.88 -> 1798.88)
    line = re.sub(r"\b(\d)\s+(\d{3}\.\d{2})\b", r"\1\2", line)
    line = re.sub(r"\b(\d)\s+(\d{3})\s+(\d{2})\b", r"\1\2.\3", line)
    line = re.sub(r"\b(\d{2,6})\s+(\d{2})\b(?!\s*[%.\d])", r"\1.\2", line)

    # Remove lone stray percentages attached to descriptions
    line = re.sub(r"@?\s*\d+(?:\.\d+)?%", "", line)

    # Detach attached currency symbols (e.g. item$54.00 -> item $54.00, RM12.50 -> RM 12.50)
    line = re.sub(r"([A-Za-z0-9])([\$₹€£¥₩]|RM|MYR|USD|EUR|GBP|INR|CHF|CAD|AUD|SGD)", r"\1 \2", line)
    line = re.sub(r"([\$₹€£¥₩]|RM|MYR|USD|EUR|GBP|INR|CHF|CAD|AUD|SGD)([A-Za-z])", r"\1 \2", line)

    # Repair spaced decimals (e.g. 82 . 46 -> 82.46, 150 , 00 -> 150.00)
    line = re.sub(r"(\d+)\s*[.,]\s*(\d{1,2})\b", r"\1.\2", line)

    # Repair bracket/pipe/bar mistaken for 1 after currency symbol (e.g. $] 82.46 -> $182.46)
    line = re.sub(r"([\$₹€£¥₩]|RM|MYR)\s*[\]\|lI1]\s*(\d+)", r"\1 1\2", line)

    # Repair 'O' or 'o' mistaken for '0' in amounts (e.g. 25.o0 -> 25.00, 1O.50 -> 10.50)
    line = re.sub(r"(?<=\d)[oO](?=\.\d)", "0", line)
    line = re.sub(r"(?<=\d\.)[oO]\b", "0", line)
    line = re.sub(r"(?<=\d\.)[oO]{2}\b", "00", line)

    return clean_whitespace(line)


# -----------------------------------------------------------------------------
# Spatial Line & Column Clustering
# -----------------------------------------------------------------------------
def cluster_words_into_spatial_lines(
    data: Dict[str, List[Any]],
    min_confidence: float = 20.0
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Cluster word bounding boxes into visually aligned 2D horizontal lines.
    Groups words whose vertical centers overlap and orders them horizontally (left to right).
    """
    n_boxes = len(data["text"])
    words = []

    for i in range(n_boxes):
        text = str(data["text"][i]).strip()
        conf = float(data["conf"][i])
        if not text or conf < min_confidence:
            continue

        w = int(data["width"][i])
        h = int(data["height"][i])
        x = int(data["left"][i])
        y = int(data["top"][i])

        words.append({
            "text": text,
            "conf": conf,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "cy": y + (h / 2.0),
            "cx": x + (w / 2.0),
        })

    if not words:
        return [], []

    # Sort words by vertical coordinate
    words.sort(key=lambda w: (w["y"], w["x"]))

    # Group into lines by vertical proximity
    lines_of_words: List[List[Dict[str, Any]]] = []
    for word in words:
        placed = False
        for line in lines_of_words:
            # Check vertical overlap with line reference
            ref_word = line[0]
            y_diff = abs(word["cy"] - ref_word["cy"])
            avg_h = (word["h"] + ref_word["h"]) / 2.0

            if y_diff < max(8, avg_h * 0.55):
                line.append(word)
                placed = True
                break

        if not placed:
            lines_of_words.append([word])

    # Sort lines vertically and sort words inside each line horizontally
    lines_of_words.sort(key=lambda line: sum(w["cy"] for w in line) / len(line))

    structured_lines = []
    all_words_with_line_idx = []

    for line_idx, line in enumerate(lines_of_words):
        line.sort(key=lambda w: w["x"])
        line_text = " ".join(w["text"] for w in line)
        repaired = repair_ocr_line(line_text)
        if repaired:
            structured_lines.append(repaired)
            for w in line:
                w["line_idx"] = line_idx
                all_words_with_line_idx.append(w)

    return structured_lines, all_words_with_line_idx


# -----------------------------------------------------------------------------
# Multi-PSM Spatial OCR Execution
# -----------------------------------------------------------------------------
def run_spatial_ocr(
    image: Image.Image,
    binary_image: Optional[Image.Image] = None,
    psm_candidates: Optional[List[int]] = None
) -> Dict[str, Any]:
    """
    Run spatial multi-pass OCR on a receipt image.
    Uses Tesseract image_to_data for word coordinates, confidences, and spatial line clustering.
    Falls back across PSM modes (6 -> 4 -> 3 -> 11) and binarized variants.
    """
    configure_tesseract()

    # Pass 1: Try direct PSM 6 extraction on image (robust against tabular thermal receipts)
    try:
        raw_str = pytesseract.image_to_string(image, config="--psm 6 --oem 3")
        lines_str = [repair_ocr_line(clean_whitespace(x)) for x in raw_str.splitlines() if repair_ocr_line(clean_whitespace(x))]
        if len(lines_str) >= 6:
            return {
                "raw_text": "\n".join(lines_str),
                "lines": lines_str,
                "words": [],
                "average_confidence": 88.0,
                "word_count": sum(len(l.split()) for l in lines_str),
                "psm_used": 6,
            }
    except Exception:
        pass

    if psm_candidates is None:
        psm_candidates = [6, 4, 3, 11]

    best_result: Optional[Dict[str, Any]] = None
    best_score = -1.0

    target_images = [image]
    if binary_image is not None:
        target_images.append(binary_image)

    for img_variant in target_images:
        for psm in psm_candidates:
            config = f"--psm {psm} --oem 3"
            try:
                data = pytesseract.image_to_data(img_variant, config=config, output_type=Output.DICT)
                lines, words = cluster_words_into_spatial_lines(data, min_confidence=15.0)

                raw_text = "\n".join(lines)
                valid_confs = [w["conf"] for w in words if w["conf"] > 0]
                avg_conf = float(np.mean(valid_confs)) if valid_confs else 0.0

                # Score based on text length, word count, and average confidence
                char_count = len(raw_text.strip())
                word_count = len(words)
                score = (avg_conf * 0.4) + (min(char_count, 1500) / 1500.0 * 40.0) + (min(word_count, 150) / 150.0 * 20.0)

                if score > best_score:
                    best_score = score
                    best_result = {
                        "raw_text": raw_text,
                        "lines": lines,
                        "words": words,
                        "average_confidence": round(avg_conf, 2),
                        "word_count": word_count,
                        "psm_used": psm,
                    }

                # If we get a very high quality extraction (100+ chars and 75%+ confidence), we can accept it
                if char_count > 120 and avg_conf > 78.0:
                    break
            except Exception:
                continue

        if best_result and best_result.get("word_count", 0) > 20 and best_result.get("average_confidence", 0) > 75.0:
            break

    if best_result is None or not best_result.get("lines"):
        # Fallback to plain image_to_string
        try:
            raw = pytesseract.image_to_string(image, config="--psm 6")
        except Exception:
            raw = ""
        lines = [repair_ocr_line(clean_whitespace(x)) for x in raw.splitlines() if clean_whitespace(x)]
        best_result = {
            "raw_text": raw,
            "lines": lines,
            "words": [],
            "average_confidence": 50.0 if lines else 0.0,
            "word_count": sum(len(l.split()) for l in lines),
            "psm_used": 6,
        }

    return best_result
