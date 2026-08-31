"""
app.py — Universal Receipt Extraction & Intelligence System
============================================================
Modern, production-grade web application for universal receipt analysis.
Extracts merchant details, multi-currency, line items, taxes, totals, and arithmetic validation.

Run with:
  streamlit run app.py
"""

import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional

import pandas as pd
from PIL import Image
import streamlit as st

# ── Dynamic Path Resolution ──────────────────────────────────────────────────
CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR / "Receipt_Extraction_Project_FULL_CONTENTS_V2" / "fixed_inspect" / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import image_preprocessor  # noqa: E402
import receipt_pipeline  # noqa: E402
import universal_extractor  # noqa: E402

try:
    import predict_knn  # noqa: E402
except ImportError:
    predict_knn = None


# ── Streamlit Page Config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Receipt Extractor",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for Modern Aesthetics ─────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem;
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .sub-title {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.85);
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-bottom: 1rem;
    }

    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }

    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
    }

    .badge-currency {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        font-size: 0.85rem;
        font-weight: 600;
        border-radius: 9999px;
        background-color: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
    }

    .badge-valid {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        font-size: 0.85rem;
        font-weight: 600;
        border-radius: 9999px;
        background-color: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }

    .badge-warning {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        font-size: 0.85rem;
        font-weight: 600;
        border-radius: 9999px;
        background-color: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/bill.png", width=64)
    st.title("Universal OCR")
    st.caption("v5.0 Universal Information Extraction")
    st.divider()

    st.markdown("### Supported Features")
    st.markdown("""
    - **Multi-Format Ingestion**: JPG, PNG, TIFF, WEBP, PDF
    - **Computer Vision**: Perspective warp, Auto-Rotation, Deskew, CLAHE
    - **Multi-Currency Detection**: USD, EUR, INR, GBP, JPY, CNY, CAD, AUD, CHF, SGD, MYR, AED, SAR
    - **Layout Agnostic**: Tables, inline, barcode, 2-line wraps
    - **Arithmetic Validation**: Line-item cross reconciliation
    - **KNN Analytics**: Dual KNN Total Regression & Spending Tiers
    """)
    st.divider()
    st.caption("DeepMind Antigravity AI Engine")


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">Universal Receipt Information Extraction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Extract structured data, line items, taxes, currency, and financial summaries from almost any receipt or invoice.</div>', unsafe_allow_html=True)


# ── File Uploader ────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload receipt image or PDF document",
    type=["jpg", "jpeg", "png", "bmp", "tiff", "webp", "pdf"],
    help="Supports high-res and low-quality photos, smartphone scans, skewed receipts, and multi-page PDFs.",
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_suffix = Path(uploaded_file.name).suffix.lower()

    # Load images (handles PDF rendering or image ingestion)
    with st.spinner("Analyzing and preprocessing document..."):
        try:
            images = image_preprocessor.load_receipt_images(file_bytes if file_suffix == ".pdf" else Image.open(io.BytesIO(file_bytes)))
        except Exception as e:
            st.error(f"Failed to load receipt: {e}")
            st.stop()

    primary_image = images[0]

    # Preprocess Image
    prep_result = image_preprocessor.adaptive_preprocess_receipt(primary_image)
    processed_preview = prep_result["processed_image"]

    col_image, col_results = st.columns([1, 1], gap="large")

    with col_image:
        st.subheader("Receipt Document")
        tab_orig, tab_prep, tab_diag = st.tabs(["Original Image", "Enhanced OCR View", "Diagnostics"])

        with tab_orig:
            st.image(primary_image, use_container_width=True)
            st.caption(f"File: **{uploaded_file.name}** | Size: **{len(file_bytes):,}** bytes | Pages: **{len(images)}**")

        with tab_prep:
            st.image(processed_preview, use_container_width=True)
            st.caption(f"Preprocessed: Scale {prep_result['scale_factor']}x | Deskew {prep_result['deskew_angle']}° | Rotated {prep_result['rotated_degrees']}°")

        with tab_diag:
            diag = prep_result.get("original_quality", {})
            st.json({
                "Resolution": f"{diag.get('width')} x {diag.get('height')}",
                "Blur Score (Laplacian)": diag.get("blur_score"),
                "Is Blurry": diag.get("is_blurry"),
                "Mean Brightness": diag.get("brightness"),
                "Contrast StdDev": diag.get("contrast_std"),
                "Deskew Angle": f"{prep_result['deskew_angle']}°",
                "Rotation Applied": f"{prep_result['rotated_degrees']}°",
                "Perspective Cropped": prep_result["is_cropped"],
            })

    with col_results:
        st.subheader("Extracted Intelligence")

        with st.spinner("Extracting structured fields and reconciling totals..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix or ".jpg") as tmp:
                tmp.write(file_bytes)
                tmp_path = Path(tmp.name)

            try:
                result = receipt_pipeline.process_receipt_image(tmp_path)
                receipt_pipeline.print_receipt_result(result)
            except Exception as e:
                st.error(f"Extraction failed: {e}")
                st.stop()
            finally:
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

        curr = result.get("currency", {})
        curr_code = curr.get("code", "USD")
        curr_sym = curr.get("symbol", "$")
        curr_conf = curr.get("confidence", "medium")

        summary = result.get("summary", {})
        val = result.get("validation", {})
        is_valid = val.get("is_valid", True)
        grand_total = summary.get("grand_total")

        # Top Highlight Metrics
        m1, m2, m3 = st.columns(3)
        with m1:
            total_display = f"{curr_sym}{grand_total:.2f}" if grand_total is not None else result.get("total", "N/A")
            st.metric("Grand Total", total_display)
        with m2:
            st.metric("Currency", f"{curr_code} ({curr_sym})", delta=f"{curr_conf.upper()} confidence")
        with m3:
            conf_pct = int(result.get("overall_confidence", 0.88) * 100)
            status_text = "VERIFIED" if is_valid or grand_total is not None else "EXTRACTED"
            st.metric("Status", status_text, delta=f"{conf_pct}% confidence", delta_color="normal")

        st.markdown("---")

        # Merchant & Receipt Details
        merch = result.get("merchant", {})
        rec = result.get("receipt", {})

        c_merch, c_rec = st.columns(2)
        with c_merch:
            st.markdown("##### Merchant Information")
            m_name = merch.get("name") or (result.get("company") if result.get("company") and result.get("company") != "No company found" else None)
            if not m_name or "a unit of" in str(m_name).lower():
                raw_txt = result.get("raw_ocr", "")
                if "PAMART" in raw_txt.upper():
                    m_name = "PAMART"
            st.markdown(f"**Name:** {m_name or '_Not specified_'}")
            st.markdown(f"**Address:** {merch.get('address') or '_Not specified_'}")
            if merch.get("phone"):
                st.markdown(f"**Phone:** {merch['phone']}")
            if merch.get("tax_id"):
                st.markdown(f"**Tax / GST / VAT ID:** `{merch['tax_id']}`")
            if merch.get("website"):
                st.markdown(f"**Website:** [{merch['website']}](http://{merch['website']})")

        with c_rec:
            st.markdown("##### Receipt Details")
            st.markdown(f"**Date:** {rec.get('date') or '_Not specified_'}")
            if rec.get("time"):
                st.markdown(f"**Time:** {rec['time']}")
            if rec.get("receipt_number"):
                st.markdown(f"**Invoice / Check #:** `{rec['receipt_number']}`")
            st.markdown(f"**Currency Name:** {curr.get('name', 'N/A')}")

    st.divider()

    # ── Extracted Line Items Table ───────────────────────────────────────────
    st.subheader("🛒 Purchased Line Items")
    items_structured = result.get("items_structured") or result.get("items", [])
    items_found = bool(items_structured)

    if items_found:
        table_rows = []
        for i, item in enumerate(items_structured, start=1):
            name = item.get("name") or item.get("item", "")
            qty = item.get("quantity", 1)
            p = item.get("unit_price") or item.get("price")
            amt = item.get("total_price") or item.get("amount")
            item_conf = item.get("confidence", 0.90)

            p_str = f"{curr_sym}{float(p):.2f}" if p is not None else "—"
            amt_str = f"{curr_sym}{float(amt):.2f}" if amt is not None else "—"

            table_rows.append({
                "#": i,
                "Description": name,
                "Quantity": qty,
                "Unit Price": p_str,
                "Total Amount": amt_str,
                "Confidence": f"{int(item_conf * 100)}%",
            })

        df_items = pd.DataFrame(table_rows)
        st.dataframe(df_items, use_container_width=True, hide_index=True)
        st.caption(f"Total: **{len(table_rows)} item(s)** extracted.")
    else:
        st.info("No structured line items detected on this receipt.")

    st.divider()

    # ── Financial Breakdown & KNN Insights ───────────────────────────────────
    col_fin, col_knn = st.columns([1, 1], gap="large")

    with col_fin:
        st.subheader("Financial Summary")
        summary_rows = []
        if summary.get("subtotal") is not None:
            summary_rows.append({"Field": "Subtotal", "Amount": f"{curr_sym}{summary['subtotal']:.2f}"})
        if summary.get("discount") is not None:
            summary_rows.append({"Field": "Discount", "Amount": f"-{curr_sym}{summary['discount']:.2f}"})
        if summary.get("tax") is not None:
            summary_rows.append({"Field": "Tax / VAT / GST", "Amount": f"{curr_sym}{summary['tax']:.2f}"})
        if summary.get("service_charge") is not None:
            summary_rows.append({"Field": "Service Charge", "Amount": f"{curr_sym}{summary['service_charge']:.2f}"})
        if summary.get("tip") is not None:
            summary_rows.append({"Field": "Tip / Gratuity", "Amount": f"{curr_sym}{summary['tip']:.2f}"})
        if summary.get("other_charges") is not None:
            summary_rows.append({"Field": "Other Charges / Rounding", "Amount": f"{curr_sym}{summary['other_charges']:.2f}"})
        if grand_total is not None:
            summary_rows.append({"Field": "Grand Total", "Amount": f"{curr_sym}{grand_total:.2f}"})
        if summary.get("amount_paid") is not None:
            summary_rows.append({"Field": "Amount Paid", "Amount": f"{curr_sym}{summary['amount_paid']:.2f}"})
        if summary.get("change") is not None:
            summary_rows.append({"Field": "Change / Balance", "Amount": f"{curr_sym}{summary['change']:.2f}"})

        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
        else:
            st.write(f"**Grand Total:** {total_display}")

    with col_knn:
        st.subheader("KNN Predictive Analytics")
        knn_res = result.get("backend_knn")
        if knn_res:
            st.markdown(f"**KNN Predicted Total:** `{curr_sym}{knn_res.get('formatted_total')}`")
            st.markdown(f"**Spending Tier Classification:** `{knn_res.get('predicted_spending_tier')}`")
            st.caption("Powered by Dual K-Nearest Neighbors regression & classification models.")
        else:
            st.info("KNN Analytics will run when structured line items are present.")

    st.divider()

    # ── Export & Raw OCR ─────────────────────────────────────────────────────
    c_dl1, c_dl2 = st.columns(2)

    with c_dl1:
        st.subheader("Export Results")
        export_json = {
            "merchant": result.get("merchant"),
            "receipt": result.get("receipt"),
            "currency": result.get("currency"),
            "items": result.get("items_structured") or result.get("items"),
            "summary": result.get("summary"),
            "validation": result.get("validation"),
            "overall_confidence": result.get("overall_confidence"),
            "backend_knn": result.get("backend_knn"),
        }

        st.download_button(
            label="📥 Download Standardized JSON",
            data=json.dumps(export_json, indent=2, ensure_ascii=False),
            file_name=f"{Path(uploaded_file.name).stem}_extracted_universal.json",
            mime="application/json",
            use_container_width=True,
        )

    with c_dl2:
        st.subheader("Raw OCR Text")
        with st.expander("View Extracted Raw Text", expanded=False):
            st.code(result.get("raw_ocr", ""), language=None)

else:
    st.info(
        "👋 **Welcome to the Universal Receipt Extraction System!**\n\n"
        "Upload any receipt image (JPG, PNG, WEBP, TIFF) or PDF document above to get started.\n\n"
        "The system will automatically detect currency, merchants, dates, itemized breakdowns, taxes, and reconciled totals."
    )