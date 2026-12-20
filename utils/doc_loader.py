import base64
import io
import os
import shutil
from typing import List, Tuple
import fitz  # PyMuPDF
from PIL import Image, UnidentifiedImageError
import pytesseract


class DocumentLoadError(Exception):
    """Raised with a user-friendly message when an uploaded file cannot be read."""


# ------------------------------------------------------------
# Tesseract setup (Windows local + Linux / Streamlit Cloud)
# On Streamlit Cloud the binary comes from packages.txt (tesseract-ocr)
# ------------------------------------------------------------
TESSERACT_CANDIDATES = [
    os.getenv("TESSERACT_CMD", ""),
    shutil.which("tesseract") or "",
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]

for candidate in TESSERACT_CANDIDATES:
    if candidate and os.path.exists(candidate):
        pytesseract.pytesseract.tesseract_cmd = candidate
        break


def image_to_base64(img: Image.Image, fmt: str = "JPEG") -> str:
    buffer = io.BytesIO()
    img.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def run_tesseract_ocr(image_bytes: bytes) -> str:
    """Runs Tesseract OCR on an image bytes buffer; returns empty string on failure."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        gray = img.convert("L")
        return pytesseract.image_to_string(gray).strip()
    except Exception:
        return ""


def load_uploaded_document(uploaded_file) -> Tuple[str, List[str], str]:
    """
    Returns:
        extracted_text (str): Digital PDF text (if available)
        image_b64_list (list[str]): Base64 images for Vision models
        ocr_text (str): Fallback OCR text from Tesseract

    Raises:
        DocumentLoadError: with a friendly message if the file is empty,
        corrupt, password-protected or not a supported document.
    """
    if uploaded_file is None:
        return "", [], ""

    file_name = (uploaded_file.name or "").lower()
    file_bytes = uploaded_file.getvalue()
    extracted_text = ""
    image_b64_list: List[str] = []
    ocr_parts: List[str] = []

    if not file_bytes:
        raise DocumentLoadError(
            "Yeh file khali (empty) hai. Please ek valid PDF ya image upload karein."
        )

    if file_name.endswith(".pdf"):
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception:
            raise DocumentLoadError(
                "PDF file read nahi ho saki (corrupt ya invalid lag rahi hai). "
                "Please dobara export/download karke upload karein."
            )

        try:
            if doc.needs_pass or doc.is_encrypted:
                raise DocumentLoadError(
                    "Yeh PDF password-protected hai. Please password hata kar "
                    "(unlocked copy) upload karein."
                )
            if len(doc) == 0:
                raise DocumentLoadError("Is PDF mein koi page nahi mila.")

            text_parts = []
            for page_index in range(len(doc)):
                page = doc[page_index]
                page_text = page.get_text("text").strip()
                if page_text:
                    text_parts.append(f"--- Page {page_index + 1} ---\n{page_text}")

                if page_index < 3:
                    pix = page.get_pixmap(dpi=150)
                    img_bytes = pix.tobytes("png")
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    image_b64_list.append(image_to_base64(img, "JPEG"))
                    if not page_text:
                        t_txt = run_tesseract_ocr(img_bytes)
                        if t_txt:
                            ocr_parts.append(t_txt)
        except DocumentLoadError:
            raise
        except Exception:
            raise DocumentLoadError(
                "PDF ke pages read karne mein masla aaya. Please clear PDF ya image upload karein."
            )
        finally:
            doc.close()

        extracted_text = "\n\n".join(text_parts).strip()
    else:
        try:
            img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise DocumentLoadError(
                "Yeh file valid image nahi hai (ya corrupt hai). "
                "Please JPG / PNG image ya PDF upload karein."
            )
        max_side = 1600
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side))
        image_b64_list.append(image_to_base64(img, "JPEG"))

        t_txt = run_tesseract_ocr(file_bytes)
        if t_txt:
            ocr_parts.append(t_txt)

    return extracted_text, image_b64_list, "\n\n".join(ocr_parts).strip()