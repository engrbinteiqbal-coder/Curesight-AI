import json
import os
from typing import Optional
from groq import Groq


AUDIT_MODEL = "openai/gpt-oss-120b"


def _get_groq_client(api_key: Optional[str] = None) -> Groq:
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise ValueError("GROQ_API_KEY is missing. Please set it in .env or sidebar.")
    return Groq(api_key=key)


def _safe_json_parse(raw_content: str) -> dict:
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)


def audit_clinical_data(parsed_data: dict, api_key: Optional[str] = None) -> dict:
    """
    Agent 2: Audits parsed lab values and medications for abnormalities,
    possible interactions, cautions, and red-flag symptoms.
    """
    # Empty-doc guard: prevent false "Routine Follow-up" when extraction failed
    parser_source = (parsed_data or {}).get("parser_source", "")
    has_labs = bool((parsed_data or {}).get("lab_tests"))
    has_meds = bool((parsed_data or {}).get("medications"))
    has_clean_text = bool(((parsed_data or {}).get("extracted_clean_text") or "").strip())

    if parser_source == "none" and not (has_labs or has_meds or has_clean_text):
        return {
            "lab_findings": [],
            "medication_findings": [],
            "potential_interactions": [],
            "red_flags_and_urgency": [
                "Document text/medicines could not be extracted. Paste the report/prescription text or verify manually with a doctor/pharmacist."
            ],
            "overall_triage_level": "Prompt Doctor Review",
        }

    client = _get_groq_client(api_key)

    system_prompt = """You are Agent 2 (Clinical & Medication Safety Auditor) for CureSight AI.
You review structured lab results and medications extracted from a patient document to help flag items worth discussing with a doctor or pharmacist.
Important safety rules:
- Do NOT make a definitive medical diagnosis.
- Clearly distinguish between Normal, Low/High/Borderline, and Urgent/Red-Flag items.
- Only reference tests or medicines present in the provided parsed data.
- For every medication, ALWAYS start `timing_and_caution` with the exact extracted schedule/frequency/timing from `parsed_data` (e.g., morning/night or bedtime pattern).
- Do NOT replace an extracted schedule with a generic "usually once daily" claim; if typical textbook timing differs from the extracted schedule, explicitly note: "Extracted schedule differs from typical textbook timing — verify with prescriber."
- If no labs or medications are present in `parsed_data`, do NOT invent findings and do NOT claim everything is normal; keep `overall_triage_level` as "Prompt Doctor Review" unless urgent text demands otherwise.
- Return ONLY valid JSON matching this exact schema:
{
  "lab_findings": [
    {
      "test_name": "string",
      "observed_value": "string",
      "status": "Normal | Low | High | Borderline | Unclear",
      "clinical_note": "brief plain-English note on what this status means"
    }
  ],
  "medication_findings": [
    {
      "medicine_name": "string",
      "general_purpose": "brief plain-English role of this medicine class",
      "timing_and_caution": "extracted timing first, followed by mismatch note (if any) and food/safety caution"
    }
  ],
  "potential_interactions": [
    "concise interaction or overlapping-effect note if multiple meds are present, else empty list"
  ],
  "red_flags_and_urgency": [
    "warning signs that require prompt doctor/urgent care evaluation"
  ],
  "overall_triage_level": "Routine Follow-up | Prompt Doctor Review | Seek Urgent Care"
}"""

    payload_str = json.dumps(parsed_data, ensure_ascii=False, indent=2)

    response = client.chat.completions.create(
        model=AUDIT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Audit this parsed medical data:\n\n{payload_str}",
            },
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )

    raw_out = response.choices[0].message.content or "{}"
    try:
        audited = _safe_json_parse(raw_out)
    except json.JSONDecodeError:
        audited = {
            "lab_findings": [],
            "medication_findings": [],
            "potential_interactions": [],
            "red_flags_and_urgency": ["Please review the original report directly with a qualified doctor."],
            "overall_triage_level": "Prompt Doctor Review",
        }

    audited.setdefault("lab_findings", [])
    audited.setdefault("medication_findings", [])
    audited.setdefault("potential_interactions", [])
    audited.setdefault("red_flags_and_urgency", [])
    audited.setdefault("overall_triage_level", "Prompt Doctor Review")
    return audited