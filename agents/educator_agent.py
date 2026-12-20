import json
import os
from typing import Optional
from groq import Groq


EDUCATOR_MODEL = "openai/gpt-oss-120b"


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


def generate_patient_education(
    parsed_data: dict,
    audited_data: dict,
    urdu_script_mode: str = "Roman Urdu",
    api_key: Optional[str] = None,
) -> dict:
    """
    Agent 3: Produces clear English and Urdu (Roman Urdu or Urdu script)
    summaries, lifestyle discussion points, and questions for the doctor.
    """
    client = _get_groq_client(api_key)

    urdu_style_instruction = (
        "Write Urdu explanations in clear Roman Urdu (e.g., 'Aap ki report ke mutabiq...')."
        if urdu_script_mode == "Roman Urdu"
        else "Write Urdu explanations in natural Urdu script (اردو)."
    )

    system_prompt = f"""You are Agent 3 (Bilingual Patient Educator) for CureSight AI.
Your goal is to explain lab findings and prescriptions empathetically, clearly, and simply to a patient or family caregiver—without medical jargon or diagnosing conditions.
{urdu_style_instruction}

Return ONLY valid JSON matching this exact schema:
{{
  "english_summary": "clear, structured plain-English overview of key takeaways",
  "urdu_summary": "clear, structured Urdu overview matching the requested Urdu style",
  "lifestyle_and_diet_points": [
    "practical general diet or daily routine point to discuss with a doctor/nutritionist"
  ],
  "questions_for_doctor": [
    "specific, helpful question #1 for the upcoming doctor visit",
    "specific, helpful question #2",
    "specific, helpful question #3",
    "specific, helpful question #4",
    "specific, helpful question #5"
  ],
  "disclaimer_reminder": "brief reminder to consult a licensed healthcare professional before changing any medication or diet"
}}"""

    context_payload = {
        "parsed_summary": {
            "document_type": parsed_data.get("document_type"),
            "lab_tests": parsed_data.get("lab_tests", []),
            "medications": parsed_data.get("medications", []),
        },
        "clinical_audit": audited_data,
    }

    response = client.chat.completions.create(
        model=EDUCATOR_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Create patient education guidance from this analysis:\n\n{json.dumps(context_payload, ensure_ascii=False, indent=2)}",
            },
        ],
        temperature=0.35,
        response_format={"type": "json_object"},
    )

    raw_out = response.choices[0].message.content or "{}"
    try:
        edu = _safe_json_parse(raw_out)
    except json.JSONDecodeError:
        edu = {
            "english_summary": "Unable to format structured summary; please review the findings table above.",
            "urdu_summary": "Summary format karne mein masla aaya; barah-e-karam upar di gayi maloomat dekhein.",
            "lifestyle_and_diet_points": [],
            "questions_for_doctor": [
                "Which values or medications need closest attention right now?",
                "Should I adjust any daily habits or timing before my next checkup?",
                "When should I repeat these tests or follow up with you?",
            ],
            "disclaimer_reminder": "Always consult a qualified doctor or pharmacist before making health decisions.",
        }

    edu.setdefault("english_summary", "")
    edu.setdefault("urdu_summary", "")
    edu.setdefault("lifestyle_and_diet_points", [])
    edu.setdefault("questions_for_doctor", [])

    # FR-5: always return between 4 and 6 doctor questions
    generic_questions = [
        "Which values or medications need closest attention right now?",
        "Should I adjust any daily habits or timing before my next checkup?",
        "When should I repeat these tests or follow up with you?",
        "Are there any side effects or warning signs I should watch for?",
    ]
    questions = [q for q in edu["questions_for_doctor"] if isinstance(q, str) and q.strip()]
    for q in generic_questions:
        if len(questions) >= 4:
            break
        if q not in questions:
            questions.append(q)
    edu["questions_for_doctor"] = questions[:6]
    edu.setdefault(
        "disclaimer_reminder",
        "Always consult a qualified doctor or pharmacist before making health decisions.",
    )
    return edu