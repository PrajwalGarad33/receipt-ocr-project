"""
image_preprocessor.py — Intelligent Image & Document Preprocessor for Receipt OCR
==================================================================================
Provides end-to-end receipt image enhancement:
  1. Multi-format input ingestion (JPG, PNG, WEBP, BMP, TIFF, PDF rendering via pypdfium2/pdfplumber).
  2. Quality metrics assessment (blur detection via Laplacian variance, brightness & contrast analysis).
  3. Orientation detection & auto-rotation (0, 90, 180, 270 degrees via Tesseract OSD / Hough line clustering).
  4. Perspective correction & border cropping (contour detection + 4-point perspective warp).
  5. Deskewing (minAreaRect on text contours & Hough transform line angle detection).
  6. Shadow removal & illumination normalization (morphological background division + CLAHE).
  7. Selective adaptive preprocessing (applies enhancements only when needed).
"""

import io
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import cv2
except ImportError:
    cv2 = None

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import pytesseract


# -----------------------------------------------------------------------------
# Input Ingestion & PDF Handling
# -----------------------------------------------------------------------------
def load_receipt_images(
    image_input: Union[str, Path, bytes, Image.Image]
) -> List[Image.Image]:
    """
    Load receipt image(s) from a file path, raw bytes, or PIL Image.
    If the file is a PDF, renders all pages to high-resolution (300 DPI) PIL images.
    """
    if isinstance(image_input, Image.Image):
        return [image_input.convert("RGB")]

    # Check if input is bytes or path
    if isinstance(image_input, (str, Path)):
        file_path = Path(image_input)
        if not file_path.exists():
            raise FileNotFoundError(f"Receipt file not found: {file_path}")
        suffix = file_path.suffix.lower()

        # Handle PDF documents
        if suffix == ".pdf":
            return render_pdf_to_images(file_path)
        else:
            with open(file_path, "rb") as f:
                img_bytes = f.read()
            return [Image.open(io.BytesIO(img_bytes)).convert("RGB")]

    elif isinstance(image_input, bytes):
        # Check PDF magic header '%PDF'
        if image_input.startswith(b"%PDF"):
            return render_pdf_bytes_to_images(image_input)
        return [Image.open(io.BytesIO(image_input)).convert("RGB")]

    raise ValueError(f"Unsupported image input type: {type(image_input)}")


def render_pdf_to_images(pdf_path: Path, dpi: int = 300) -> List[Image.Image]:
    """Render PDF pages to PIL Images at high resolution."""
    images = []
    # 1. Try pypdfium2 (fastest and highest fidelity)
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(pdf_path))
        scale = dpi / 72.0
        for page in pdf:
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil().convert("RGB")
            images.append(pil_img)
        if images:
            return images
    except Exception:
        pass

    # 2. Try pdfplumber / pypdf
    try:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page in pdf.pages:
                im = page.to_image(resolution=dpi)
                images.append(im.original.convert("RGB"))
        if images:
            return images
    except Exception:
        pass

    raise RuntimeError(f"Unable to render PDF document: {pdf_path}")


def render_pdf_bytes_to_images(pdf_bytes: bytes, dpi: int = 300) -> List[Image.Image]:
    """Render PDF bytes to PIL Images."""
    images = []
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(pdf_bytes)
        scale = dpi / 72.0
        for page in pdf:
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil().convert("RGB")
            images.append(pil_img)
        if images:
            return images
    except Exception:
        pass
    raise RuntimeError("Failed to render PDF from raw bytes.")


# -----------------------------------------------------------------------------
# Image Quality & Diagnostics
# -----------------------------------------------------------------------------
def detect_image_quality(image: Image.Image) -> Dict[str, Any]:
    """
    Analyze image quality metrics:
      - Blur score: Variance of the Laplacian. Values < 80 indicate significant blur.
      - Brightness: Mean grayscale intensity (0-255).
      - Contrast: Standard deviation of pixel intensities.
      - Dimensions & Aspect Ratio.
    """
    arr = np.array(image.convert("L"), dtype="float64")
    h, w = arr.shape

    # Blur detection via Laplacian variance
    if cv2 is not None:
        laplacian_var = float(cv2.Laplacian(arr.astype(np.uint8), cv2.CV_64F).var())
    else:
        # Pure NumPy 3x3 Laplacian convolution kernel [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        laplacian_var = float(np.var(lap))

    is_blurry = laplacian_var < 75.0
    mean_brightness = float(np.mean(arr))
    contrast_std = float(np.std(arr))

    is_dark = mean_brightness < 80.0
    is_overexposed = mean_brightness > 225.0 and contrast_std < 35.0

    return {
        "width": w,
        "height": h,
        "aspect_ratio": round(w / max(h, 1), 3),
        "blur_score": round(laplacian_var, 2),
        "is_blurry": is_blurry,
        "brightness": round(mean_brightness, 2),
        "contrast_std": round(contrast_std, 2),
        "is_dark": is_dark,
        "is_overexposed": is_overexposed,
    }


# -----------------------------------------------------------------------------
# Orientation Detection & Auto-Rotation
# -----------------------------------------------------------------------------
def detect_orientation_and_rotate(image: Image.Image) -> Tuple[Image.Image, int]:
    """
    Detect text orientation (0, 90, 180, 270 degrees) using Tesseract OSD
    and rotate image upright.
    """
    try:
        w, h = image.size
        sample = image
        if max(w, h) > 1600:
            scale = 1600.0 / max(w, h)
            sample = image.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)

        osd = pytesseract.image_to_osd(sample, output_type=pytesseract.Output.DICT)
        rotate_angle = int(osd.get("rotate", 0))
        confidence = float(osd.get("orientation_conf", 0.0))

        if rotate_angle in (90, 180, 270) and confidence >= 1.5:
            rotated = image.rotate(-rotate_angle, expand=True, fillcolor=(255, 255, 255))
            return rotated, rotate_angle
    except Exception:
        pass

    return image, 0


# -----------------------------------------------------------------------------
# Receipt Boundary Detection & Perspective Correction
# -----------------------------------------------------------------------------
def order_points(pts: np.ndarray) -> np.ndarray:
    """Order coordinates in order: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image_np: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 4-point perspective warp given 4 corners."""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    width_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    max_width = max(int(width_a), int(width_b))

    height_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    height_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    max_height = max(int(height_a), int(height_b))

    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    if cv2 is not None:
        transform_matrix = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image_np, transform_matrix, (max_width, max_height), borderValue=(255, 255, 255))
        return warped
    return image_np


def detect_receipt_contour_and_crop(image: Image.Image) -> Tuple[Image.Image, bool]:
    """
    Detect the physical receipt paper if surrounded by darker surface/background
    and apply perspective correction.
    """
    arr = np.array(image)
    if cv2 is not None:
        if arr.ndim == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        else:
            gray = arr.copy()

        h, w = gray.shape
        total_area = h * w

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 40, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for c in contours[:5]:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            area = cv2.contourArea(approx)

            if len(approx) == 4 and (0.40 * total_area) < area < (0.95 * total_area):
                pts = approx.reshape(4, 2).astype("float32")
                min_y = float(np.min(pts[:, 1]))
                max_y = float(np.max(pts[:, 1]))

                # The detected polygon MUST span almost the full receipt (not an internal table or product box)
                # If it starts far below the top (> 12% of height) or ends far above the bottom (< 88% of height),
                # it is an internal table/box and should NOT be cropped!
                if min_y > (0.12 * h) or max_y < (0.88 * h):
                    continue

                try:
                    warped = four_point_transform(arr, pts)
                    return Image.fromarray(warped), True
                except Exception:
                    pass
    else:
        gray = np.array(image.convert("L"))
        h, w = gray.shape

    # Simple bounding box crop if bright receipt paper has dark margins
    threshold = np.mean(gray)
    bright_mask = gray > max(threshold, 128)
    if np.sum(bright_mask) > (w * h * 0.40):
        rows = np.any(bright_mask, axis=1)
        cols = np.any(bright_mask, axis=0)
        if np.any(rows) and np.any(cols):
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]
            # Ensure we do not cut away header or footer
            if rmin <= 0.12 * h and rmax >= 0.88 * h:
                rmin, rmax = max(0, rmin - 10), min(h, rmax + 10)
                cmin, cmax = max(0, cmin - 10), min(w, cmax + 10)
                crop_w = cmax - cmin
                crop_h = rmax - rmin
                if (0.50 * w < crop_w < 0.98 * w) and (0.80 * h < crop_h <= h):
                    return image.crop((cmin, rmin, cmax, rmax)), True

    return image, False


# -----------------------------------------------------------------------------
# Deskewing
# -----------------------------------------------------------------------------
def detect_skew_and_deskew(image: Image.Image) -> Tuple[Image.Image, float]:
    """
    Detect text angle and rotate image to eliminate skew.
    """
    if cv2 is None:
        return image, 0.0

    arr = np.array(image.convert("L"))
    h, w = arr.shape

    thresh = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    angles = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < 200:
            continue
        rect = cv2.minAreaRect(c)
        (center, (width, height), angle) = rect

        if width < height:
            angle = angle + 90.0
        if angle > 45.0:
            angle = angle - 90.0
        elif angle < -45.0:
            angle = angle + 90.0

        if abs(angle) > 0.3 and abs(angle) < 40.0:
            angles.append(angle)

    if not angles:
        return image, 0.0

    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.5 or abs(median_angle) > 40.0:
        return image, 0.0

    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    deskewed = cv2.warpAffine(
        arr, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )

    return Image.fromarray(deskewed), median_angle


# -----------------------------------------------------------------------------
# Shadow Removal, Contrast & Illumination Normalization
# -----------------------------------------------------------------------------
def remove_shadows_and_normalize(image: Image.Image) -> Image.Image:
    """
    Gentle, non-destructive illumination normalization and contrast enhancement
    that preserves thermal dot-matrix printing and fine text without bleaching.
    """
    gray = image.convert("L")
    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    return enhanced


# -----------------------------------------------------------------------------
# End-to-End Selective Preprocessing Pipeline
# -----------------------------------------------------------------------------
def adaptive_preprocess_receipt(
    image: Image.Image,
    force_deskew: bool = True,
    force_crop: bool = True,
) -> Dict[str, Any]:
    """
    Comprehensive, intelligent adaptive preprocessing pipeline for receipts:
      1. Quality diagnostics.
      2. Auto-orientation check and rotation.
      3. Perspective boundary crop (if external margins exist).
      4. Deskewing.
      5. Selective contrast & illumination normalization.
    """
    orig_quality = detect_image_quality(image)
    current = image.copy()

    # 1. Orientation
    current, rotated_deg = detect_orientation_and_rotate(current)

    # 2. Crop boundaries (only if safe external margins exist)
    is_cropped = False
    if force_crop:
        try:
            current, is_cropped = detect_receipt_contour_and_crop(current)
        except Exception:
            is_cropped = False

    # 3. Deskew
    deskew_angle = 0.0
    if force_deskew:
        try:
            current, deskew_angle = detect_skew_and_deskew(current)
        except Exception:
            deskew_angle = 0.0

    # 4. Upscale only if image resolution is very low (< 500px max dimension)
    cur_w, cur_h = current.size
    scale = 1
    if max(cur_w, cur_h) < 500:
        scale = 2
        current = current.resize((cur_w * scale, cur_h * scale), Image.Resampling.LANCZOS)

    # 5. Convert to clean enhanced Grayscale
    processed_gray = remove_shadows_and_normalize(current)

    # 6. Adaptive Binarization image variant
    if cv2 is not None:
        gray_np = np.array(processed_gray)
        binary_np = cv2.adaptiveThreshold(
            gray_np, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )
        binary_img = Image.fromarray(binary_np)
    else:
        gray_np = np.array(processed_gray)
        thresh_val = np.mean(gray_np) - 10
        binary_np = np.where(gray_np > thresh_val, 255, 0).astype(np.uint8)
        binary_img = Image.fromarray(binary_np)

    return {
        "processed_image": processed_gray,
        "binary_image": binary_img,
        "color_image": current,
        "rotated_degrees": rotated_deg,
        "deskew_angle": round(deskew_angle, 2),
        "is_cropped": is_cropped,
        "scale_factor": scale,
        "original_quality": orig_quality,
        "final_size": processed_gray.size,
    }
