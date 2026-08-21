"""
app.py — Receipt Extraction Web App
=====================================
Upload a receipt image and instantly extract:
  - Company Name
  - Date
  - Address
  - Items (Name, Quantity, Price, Amount)
  - Total Amount

Built with Streamlit. Run with:
  streamlit run app.py
"""

import sys
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

# ── Make sure receipt_pipeline is importable ────────────────────────────────
# receipt_pipeline.py lives in the nested src folder
SRC_DIR = Path(r"C:\Users\Asus\Downloads\Receipt_Extraction_Project_FULL_CONTENTS_V2\Receipt_Extraction_Project_FULL_CONTENTS_V2\fixed_inspect\src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import receipt_pipeline  # noqa: E402  (import after sys.path patch)


# ── Page configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Receipt Extractor",
    page_icon="🧾",
    layout="wide",
)


# ── Header ───────────────────────────────────────────────────────────────────
st.title("🧾 Receipt Extraction System")
st.markdown(
    "Upload a receipt image and the system will automatically extract "
    "the key information using OCR and structured field extraction."
)
st.divider()


# ── File uploader ────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a receipt image",
    type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
    help="Supported formats: JPG, JPEG, PNG, BMP, TIFF, WEBP",
)

if uploaded_file is not None:

    # Show the uploaded image and run extraction side by side
    col_image, col_results = st.columns([1, 1], gap="large")

    with col_image:
        st.subheader("📄 Uploaded Receipt")
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)
        st.caption(f"File: {uploaded_file.name}  |  Size: {uploaded_file.size:,} bytes")

    with col_results:
        st.subheader("📋 Extracted Information")

        with st.spinner("Running OCR and extracting fields..."):

            # Save uploaded file to a temp file so receipt_pipeline can read it
            suffix = Path(uploaded_file.name).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = Path(tmp.name)

            try:
                result = receipt_pipeline.process_receipt_image(tmp_path)
            except Exception as e:
                st.error(f"Extraction failed: {e}")
                st.stop()
            finally:
                # Clean up temp file
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

        # ── Display extracted fields ─────────────────────────────────────────

        # Company
        st.markdown("#### 🏢 Company")
        company = result.get("company", "")
        if company and company != "No company found":
            st.success(company)
        else:
            st.warning("Could not extract company name")

        # Date
        st.markdown("#### 📅 Date")
        date = result.get("date", "")
        if date and date != "No date found":
            st.success(date)
        else:
            st.warning("Could not extract date")

        # Address
        st.markdown("#### 📍 Address")
        address = result.get("address", "")
        if address and address != "No address found":
            st.success(address)
        else:
            st.warning("Could not extract address")

        # Total
        st.markdown("#### 💰 Total Amount")
        total = result.get("total", "")
        if total and total != "No total found":
            st.success(f"RM {total}" if not str(total).upper().startswith("RM") else total)
        else:
            st.warning("Could not extract total amount")

    st.divider()

    # ── Items table ──────────────────────────────────────────────────────────
    st.subheader("🛒 Extracted Items")

    items = result.get("items", [])
    items_found = result.get("items_found", False)

    if items_found and items:
        import pandas as pd

        rows = []
        for i, item in enumerate(items, start=1):
            rows.append({
                "#":       i,
                "Item":    item.get("item", ""),
                "Qty":     item.get("quantity", ""),
                "Price":   item.get("price", ""),
                "Amount":  item.get("amount", ""),
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"{len(items)} item(s) found")

    else:
        st.info("No line items could be reliably extracted from this receipt.")

    st.divider()

    # ── Raw OCR text (expandable) ────────────────────────────────────────────
    with st.expander("🔍 View Raw OCR Text", expanded=False):
        raw_ocr = result.get("raw_ocr", "")
        if raw_ocr.strip():
            st.code(raw_ocr, language=None)
        else:
            st.info("No OCR text available.")

    # ── Download JSON ────────────────────────────────────────────────────────
    st.subheader("⬇️ Download Results")

    import json

    export = {
        "image":   result.get("image", uploaded_file.name),
        "company": result.get("company", ""),
        "date":    result.get("date", ""),
        "address": result.get("address", ""),
        "total":   result.get("total", ""),
        "items":   items if items_found else [],
    }

    st.download_button(
        label="Download as JSON",
        data=json.dumps(export, indent=2, ensure_ascii=False),
        file_name=f"{Path(uploaded_file.name).stem}_extracted.json",
        mime="application/json",
    )

else:
    # ── Placeholder when no file uploaded ────────────────────────────────────
    st.info(
        "👆 Upload a receipt image above to get started.\n\n"
        "The system will extract: **Company**, **Date**, **Address**, **Items**, and **Total**."
    )

    st.markdown("### How it works")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("**1️⃣ Upload**\nSelect any receipt image from your computer")
    with col2:
        st.markdown("**2️⃣ OCR**\nTesseract reads the text from the image")
    with col3:
        st.markdown("**3️⃣ Extract**\nField extractors identify company, date, address, items, total")
    with col4:
        st.markdown("**4️⃣ Download**\nSave the structured results as JSON")