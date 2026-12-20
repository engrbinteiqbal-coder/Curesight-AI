import base64
import json
import os
from typing import List, Optional
from google import genai
from google.genai import types
from groq import Groq

TEXT_MODEL = "openai/gpt-oss-120b"
# Model IDs can be overridden from .env / Streamlit secrets without touching code
GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash-lite")
# Groq free tier can have a very low output-tokens-per-minute cap (e.g. 1000 OTPM)
GROQ_VISION_MAX_TOKENS = int(os.getenv("GROQ_VISION_MAX_TOKENS", "900"))

SCHEMA_PROMPT = """You are Agent 1 (Medical Document & Vision Parser) for CureSight AI.
FIRST check whether the input is actually a medical lab report, doctor prescription, or clinical notes.
If it is a UI screenshot, website mockup, logo, meme, selfie, watermarked stock graphic unrelated to a patient record, or any non-medical image, do NOT extract lab tests or medications. Return:
{
  "document_type": "not_medical",
  "patient_or_report_notes": "",
  "lab_tests": [],
  "medications": [],
  "spelling_uncertain": false,
  "extracted_clean_text": "",
  "extraction_warning": "This image does not appear to be a valid medical lab report or prescription. Please upload a clear medical document.",
  "parser_source": "groq_vision"
}

If it IS a medical document, extract clinical details without inventing values:
- Preserve the EXACT spelling of medicine names visible on the document whenever legible; do not silently rename or mutate drug names.
- If a medicine spelling is blurry, handwritten, partially cut off, or watermarked, keep the closest visible text in medicine_name, set "spelling_uncertain": true, and explain what needs verification in extraction_warning.

Return ONLY valid JSON:
{
  "document_type": "lab_report | prescription | mixed | not_medical | unknown",
  "patient_or_report_notes": "",
  "lab_tests": [{"test_name": "", "value": "", "unit": "", "reference_range": ""}],
  "medications": [{"medicine_name": "", "dosage_or_strength": "", "frequency_or_timing": ""}],
  "spelling_uncertain": false,
  "extracted_clean_text": "",
  "extraction_warning": "",
  "parser_source": "groq_vision | gemini_vision | tesseract_ocr | manual_text | pdf_text"
}"""


def _safe_json_parse(raw: str) -> dict:
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Model added chatty text around the JSON -> grab the outermost {...}
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _normalize_parsed(parsed: dict, parser_source: str) -> dict:
    doc_type = (parsed.get("document_type") or "unknown").strip()
    lab_tests = parsed.get("lab_tests") if isinstance(parsed.get("lab_tests"), list) else []
    medications = parsed.get("medications") if isinstance(parsed.get("medications"), list) else []
    warning = (parsed.get("extraction_warning") or "").strip()
    spelling_uncertain = bool(parsed.get("spelling_uncertain", False))

    if doc_type == "not_medical":
        lab_tests = []
        medications = []
        if not warning:
            warning = (
                "This image does not appear to be a valid medical lab report or prescription. "
                "Please upload a clear medical document."
            )
    elif medications and spelling_uncertain and "verify" not in warning.lower():
        warning = (
            f"{warning} Some medicine spellings may be uncertain; please verify against the original document."
        ).strip()

    parsed["document_type"] = doc_type
    parsed["patient_or_report_notes"] = (parsed.get("patient_or_report_notes") or "").strip()
    parsed["lab_tests"] = lab_tests
    parsed["medications"] = medications
    parsed["spelling_uncertain"] = spelling_uncertain
    parsed["extracted_clean_text"] = (parsed.get("extracted_clean_text") or "").strip()
    parsed["extraction_warning"] = warning
    parsed["parser_source"] = parser_source
    return parsed


def _parse_with_groq_vision(
    image_b64_list: List[str],
    context_text: str,
    groq_api_key: str,
) -> dict:
    client = Groq(api_key=groq_api_key, timeout=25.0)
    content = [
        {
            "type": "text",
            "text": (
                f"{SCHEMA_PROMPT}\n\n"
                f"Additional context (if any):\n{context_text or 'None'}"
            ),
        }
    ]
    for b64_img in image_b64_list[:2]:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
            }
        )

    resp = client.chat.completions.create(
        model=GROQ_VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0.1,
        max_tokens=GROQ_VISION_MAX_TOKENS,
        response_format={"type": "json_object"},
    )
    parsed = _safe_json_parse(resp.choices[0].message.content or "{}")
    return _normalize_parsed(parsed, "groq_vision")


def _parse_with_gemini_vision(
    image_b64_list: List[str],
    context_text: str,
    gemini_api_key: str,
) -> dict:
    client = genai.Client(
        api_key=gemini_api_key,
        http_options=types.HttpOptions(api_version="v1beta", timeout=60_000),  # milliseconds
    )
    contents = [
        SCHEMA_PROMPT,
        f"Additional context (if any):\n{context_text or 'None'}",
    ]
    for b64_img in image_b64_list[:2]:
        img_bytes = base64.b64decode(b64_img)
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

    resp = client.models.generate_content(
        model=GEMINI_VISION_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )
    parsed = _safe_json_parse(resp.text or "{}")
    return _normalize_parsed(parsed, "gemini_vision")


def _parse_with_groq_text(text_payload: str, source_label: str, groq_api_key: str) -> dict:
    client = Groq(api_key=groq_api_key, timeout=25.0)
    resp = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {"role": "system", "content": SCHEMA_PROMPT},
            {"role": "user", "content": text_payload},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    parsed = _safe_json_parse(resp.choices[0].message.content or "{}")
    return _normalize_parsed(parsed, source_label)


def parse_medical_document(
    extracted_text: str = "",
    image_b64_list: Optional[List[str]] = None,
    ocr_text: str = "",
    manual_text: str = "",
    groq_api_key: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
) -> dict:
    images = list(image_b64_list or [])
    clean_extracted = (extracted_text or "").strip()
    clean_ocr = (ocr_text or "").strip()
    clean_manual = (manual_text or "").strip()

    resolved_groq_key = (groq_api_key or os.getenv("GROQ_API_KEY") or "").strip()
    resolved_gemini_key = (gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()

    errors: List[str] = []

    # 1) Digital PDF text (direct, fast)
    if clean_extracted and resolved_groq_key:
        try:
            payload = "\n\n".join(x for x in [clean_manual, clean_extracted] if x)
            return _parse_with_groq_text(payload, "pdf_text", resolved_groq_key)
        except Exception as e:
            errors.append(f"PDF text parse failed: {e}")

    # 2a) Primary Vision: Groq Vision
    if images and resolved_groq_key:
        try:
            context = "\n\n".join(x for x in [clean_manual, clean_ocr] if x)
            return _parse_with_groq_vision(images, context, resolved_groq_key)
        except Exception as e:
            errors.append(f"Groq Vision failed: {e}")

    # 2b) Backup Vision: Gemini Vision (only if Groq Vision failed)
    if images and resolved_gemini_key:
        try:
            context = "\n\n".join(x for x in [clean_manual, clean_ocr] if x)
            parsed = _parse_with_gemini_vision(images, context, resolved_gemini_key)
            note = "Used Gemini Vision backup after Groq Vision failed."
            parsed["extraction_warning"] = (
                f"{parsed.get('extraction_warning', '')} {note}".strip()
            )
            return parsed
        except Exception as e:
            errors.append(f"Gemini Vision failed: {e}")

    # 3) OCR fallback via Groq text model (ONLY when Tesseract actually produced text)
    if len(clean_ocr) >= 15 and resolved_groq_key:
        try:
            combined_ocr = "\n\n".join(x for x in [clean_manual, clean_ocr] if x)
            parsed = _parse_with_groq_text(combined_ocr, "tesseract_ocr", resolved_groq_key)
            warn = "Read via Tesseract OCR fallback — please verify medicine names."
            parsed["extraction_warning"] = (
                f"{parsed.get('extraction_warning', '')} {warn}".strip()
            )
            return parsed
        except Exception as e:
            errors.append(f"Tesseract+Groq parse failed: {e}")

    # 4) Manual (pasted) text — used when the user pasted text, or as last resort
    if clean_manual and resolved_groq_key:
        try:
            return _parse_with_groq_text(clean_manual, "manual_text", resolved_groq_key)
        except Exception as e:
            errors.append(f"Manual text parse failed: {e}")

    return {
        "document_type": "unknown",
        "patient_or_report_notes": "",
        "lab_tests": [],
        "medications": [],
        "spelling_uncertain": False,
        "extracted_clean_text": clean_ocr or clean_manual or "",
        "extraction_warning": "Could not read document automatically. " + " | ".join(errors),
        "parser_source": "none",
    }