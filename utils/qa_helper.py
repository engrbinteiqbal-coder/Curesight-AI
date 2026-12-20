import json
import os
from typing import Dict, List, Optional
from groq import Groq


QA_MODEL = "openai/gpt-oss-120b"
MAX_QA_TOKENS = 900


def _get_groq_client(api_key: Optional[str] = None) -> Groq:
    key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
    if not key:
        raise ValueError("GROQ_API_KEY is missing. Please set it in .env or sidebar.")
    return Groq(api_key=key)


def answer_report_question(
    question: str,
    parsed_data: dict,
    audited_data: Optional[dict] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    urdu_script_mode: str = "Roman Urdu",
    api_key: Optional[str] = None,
) -> str:
    """
    Answers user follow-up questions grounded in the parsed document and clinical audit.
    """
    client = _get_groq_client(api_key)
    chat_history = chat_history or []

    urdu_note = (
        "Respond in clear Roman Urdu mixed with simple English medical terms where helpful."
        if urdu_script_mode == "Roman Urdu"
        else "Respond in clear Urdu script (اردو) with simple medical terms where helpful."
    )

    system_prompt = f"""You are the CureSight AI Follow-Up Assistant.
Answer the user's question using ONLY the provided medical document context and clinical audit findings.
Rules:
- Do NOT diagnose conditions or prescribe/change doses independently.
- If the answer is not in the document or audit, clearly state what is missing and suggest asking the doctor.
- Keep answers concise, complete, and easy to scan (use 3-5 short bullet points; never leave a section or list trailing off).
- {urdu_note}"""

    context_block = {
        "extracted_clean_text": (parsed_data or {}).get("extracted_clean_text", ""),
        "lab_tests": (parsed_data or {}).get("lab_tests", []),
        "medications": (parsed_data or {}).get("medications", []),
        "clinical_audit": audited_data or {},
    }

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "system",
            "content": f"Document & Audit Context:\n{json.dumps(context_block, ensure_ascii=False)}",
        },
    ]

    # Avoid duplicating the current user question if app.py already appended it to chat_history
    history_slice = chat_history[-7:]
    if (
        history_slice
        and history_slice[-1].get("role") == "user"
        and (history_slice[-1].get("content") or "").strip() == (question or "").strip()
    ):
        history_slice = history_slice[:-1]

    for msg in history_slice[-6:]:
        role = msg.get("role")
        content = msg.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": question})

    response = client.chat.completions.create(
        model=QA_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=MAX_QA_TOKENS,
    )

    choice = response.choices[0]
    reply = (choice.message.content or "").strip()
    if getattr(choice, "finish_reason", None) == "length" and reply:
        reply += "\n\n*(Note: Response reached length limit — ask to expand any point.)*"

    return reply