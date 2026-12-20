import json
import os
from pathlib import Path
import streamlit as st
from tab_styles import apply_tab_styles

from dotenv import load_dotenv

from utils.doc_loader import load_uploaded_document, DocumentLoadError
from utils.qa_helper import answer_report_question
from agents.parser_agent import parse_medical_document
from agents.auditor_agent import audit_clinical_data
from agents.educator_agent import generate_patient_education


# ============================================================
# 1. INITIAL CONFIGURATION
# ============================================================

load_dotenv()

st.set_page_config(
    page_title="CureSight AI - Medical Report Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# LOAD EXTERNAL CSS
# ============================================================

def load_css():
    css_path = Path(__file__).parent / "assets" / "style.css"

    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )
    else:
        st.warning("Custom stylesheet not found: assets/style.css")


load_css()
apply_tab_styles()

# ============================================================
# 2. SESSION STATE
# ============================================================

defaults = {
    "parsed_data": None,
    "audited_data": None,
    "education_data": None,
    "chat_history": [],
    "chat_open": False,
}

for key, default in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ============================================================
# 3. API KEY MANAGEMENT
# ============================================================

def get_api_key(name: str) -> str:

    value = os.getenv(name, "").strip()

    if not value:
        try:
            value = str(st.secrets.get(name, "")).strip()
        except Exception:
            value = ""

    return value


active_groq_key = get_api_key("GROQ_API_KEY")
active_gemini_key = get_api_key("GEMINI_API_KEY")


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def friendly_error_message(exc) -> str:
    """Turns raw API / runtime exceptions into short, user-friendly text."""
    text = str(exc).lower()
    if "429" in text or "rate limit" in text or "rate_limit" in text or "quota" in text:
        return (
            "API ki free-tier limit abhi reach ho gayi hai. "
            "Please 1-2 minute baad dobara try karein."
        )
    if "timeout" in text or "timed out" in text or "connection" in text:
        return "Network / API timeout hua. Please internet check karke dobara try karein."
    if "api key" in text or "api_key" in text or "401" in text or "403" in text:
        return "API key invalid ya missing hai. Please keys check karein."
    return "Analysis ke dauran ek unexpected masla aaya. Please dobara try karein."


def build_lab_table(audited, parsed):
    """Adds unit + reference range (from the parser) next to each audited lab finding."""
    ref_lookup = {}
    for t in (parsed or {}).get("lab_tests", []) or []:
        if isinstance(t, dict):
            ref_lookup[str(t.get("test_name", "")).strip().lower()] = t

    rows = []
    for f in audited.get("lab_findings", []) or []:
        if not isinstance(f, dict):
            continue
        src = ref_lookup.get(str(f.get("test_name", "")).strip().lower(), {})
        rows.append({
            "test_name": f.get("test_name", ""),
            "observed_value": f.get("observed_value", ""),
            "unit": src.get("unit", ""),
            "reference_range": src.get("reference_range", ""),
            "status": f.get("status", ""),
            "clinical_note": f.get("clinical_note", ""),
        })
    return rows


def build_downloadable_summary(parsed, audited, edu):

    lines = [
        "CURESIGHT AI - REPORT & PRESCRIPTION SUMMARY",
        "=" * 50,
        "Disclaimer: Educational purposes only. Not medical advice.",
        "",
        "--- ENGLISH SUMMARY ---",
        edu.get("english_summary", ""),
        "",
        "--- URDU SUMMARY ---",
        edu.get("urdu_summary", ""),
        "",
        "--- TRIAGE / REVIEW LEVEL ---",
        audited.get("overall_triage_level", "Prompt Doctor Review"),
        "",
    ]

    lab_rows = build_lab_table(audited, parsed)
    if lab_rows:
        lines.append("--- LAB RESULTS ---")
        for r in lab_rows:
            lines.append(
                f"- {r['test_name']}: {r['observed_value']} {r['unit']} "
                f"(Ref: {r['reference_range'] or 'n/a'}) -> {r['status']}. {r['clinical_note']}"
            )
        lines.append("")

    med_findings = audited.get("medication_findings", [])
    if med_findings:
        lines.append("--- MEDICATIONS ---")
        for m in med_findings:
            lines.append(f"- {m.get('medicine_name', '')}: {m.get('general_purpose', '')}")
            if m.get("timing_and_caution"):
                lines.append(f"    Timing & caution: {m.get('timing_and_caution')}")
        lines.append("")

    interactions = audited.get("potential_interactions", [])
    if interactions:
        lines.append("--- POTENTIAL INTERACTIONS ---")
        for item in interactions:
            lines.append(f"- {item}")
        lines.append("")

    lines.append("--- QUESTIONS FOR YOUR DOCTOR ---")

    for idx, question in enumerate(
        edu.get("questions_for_doctor", []), start=1
    ):
        lines.append(f"{idx}. {question}")

    lines.append("")
    lines.append("--- LIFESTYLE & DIET POINTS ---")

    for tip in edu.get("lifestyle_and_diet_points", []):
        lines.append(f"- {tip}")

    lines.append("")
    lines.append(edu.get("disclaimer_reminder", "Consult a licensed doctor or pharmacist before making health decisions."))

    return "\n".join(lines)


# ============================================================
# 6. LEFT SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center; padding: 8px 0 15px;">
            <div style="font-size:42px;">🩺</div>
            <div style="
                font-size:23px;
                font-weight:800;
                color:#15354B;
                letter-spacing:-0.6px;
            ">
                CureSight AI
            </div>
            <div style="
                font-size:12px;
                color:#718096;
                margin-top:5px;
            ">
                Healthcare Clarity Assistant
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### ⚙️ Preferences")

    urdu_mode = st.selectbox(
        "Urdu Output Style",
        options=["Roman Urdu", "Urdu Script"],
        index=0,
        help="Choose how the patient education summary should display Urdu."
    )

    st.divider()

    st.markdown("### 🛡️ Medical Safety")

    st.warning(
        "CureSight AI provides educational and informational "
        "summaries only. It does not diagnose medical conditions "
        "or replace a licensed doctor."
    )

    st.divider()

    st.markdown(
        """
        <div style="
            text-align:center;
            padding:8px 0;
            color:#718096;
            font-size:12px;
            line-height:1.8;
        ">
            <strong style="color:#15354B;">
                Powered by AI Multi-Agent Architecture
            </strong>
            <br>
            CureSight AI © 2026
            <br>
            Built for better healthcare understanding
        </div>
        """,
        unsafe_allow_html=True
    )

# ============================================================
# 7. MAIN DASHBOARD HEADER
# ============================================================

st.html("""
<div class="cs-hero">
    <div class="cs-hero-label">
        AI-POWERED HEALTHCARE ASSISTANCE
    </div>

    <h1>🩺 CureSight AI</h1>

    <p>
        Understand your medical reports with AI-powered
        analysis, medication safety reviews, and clear
        bilingual health education.
    </p>
</div>
""")

# ============================================================
# 8. DOCUMENT UPLOAD SECTION
# ============================================================

st.markdown("### 📄 Upload Medical Document")

col_left, col_right = st.columns(
    [1.2, 1],
    gap="large"
)

with col_left:

    uploaded_file = st.file_uploader(
        "Upload Lab Report or Prescription",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
    )

with col_right:

    manual_text = st.text_area(
        "Or Paste Report / Prescription Text",
        height=115,
        placeholder=(
            "Example: CBC - Hemoglobin 10.2 g/dL "
            "(Ref: 13.0-17.0), WBC 6.8..."
        ),
    )

st.write("")

analyze_clicked = st.button(
    "🚀 Analyze Document with CureSight Agents",
    type="primary",
    use_container_width=True,
)


# ============================================================
# 9. MULTI-AGENT ANALYSIS PIPELINE
# ============================================================

if analyze_clicked:

    if not active_groq_key:

        st.error(
            "GROQ_API_KEY is missing in .env or Streamlit Secrets. "
            "All three agents need it (GEMINI_API_KEY is only an optional vision backup)."
        )
        st.stop()

    if uploaded_file is None and not (
        manual_text and manual_text.strip()
    ):

        st.error(
            "Please upload a PDF/image or paste report text first."
        )
        st.stop()

    try:

        with st.status(
            "Running CureSight AI Multi-Agent Pipeline...",
            expanded=True
        ) as status:

            # STEP 1: DOCUMENT LOADING

            st.write(
                "📄 **Step 1/4:** Loading document and extracting text..."
            )

            if uploaded_file is not None:

                try:
                    extracted_text, img_b64_list, ocr_text = (
                        load_uploaded_document(uploaded_file)
                    )
                except DocumentLoadError as load_err:
                    status.update(
                        label="Could not read the uploaded file.",
                        state="error",
                        expanded=False,
                    )
                    st.error(str(load_err))
                    st.stop()

            else:

                extracted_text = ""
                img_b64_list = []
                ocr_text = ""

            # STEP 2: PARSER AGENT

            st.write(
                "🤖 **Agent 1:** Structuring lab tests and medications..."
            )

            parsed = parse_medical_document(
                extracted_text=extracted_text,
                image_b64_list=img_b64_list,
                ocr_text=ocr_text,
                manual_text=manual_text or "",
                groq_api_key=active_groq_key,
                gemini_api_key=active_gemini_key,
            )

            # GUARD: STOP ON NON-MEDICAL OR EMPTY EXTRACTION

            is_non_medical = parsed.get("document_type") == "not_medical"
            has_clinical_items = bool(
                parsed.get("lab_tests") or parsed.get("medications")
            )

            if is_non_medical or not has_clinical_items:

                st.session_state.parsed_data = None
                st.session_state.audited_data = None
                st.session_state.education_data = None

                if is_non_medical:

                    status.update(
                        label="Rejected: Not a valid medical document.",
                        state="error",
                        expanded=False,
                    )

                    st.warning(
                        parsed.get("extraction_warning")
                        or (
                            "Yeh valid medical lab report ya prescription nahi lag rahi. "
                            "Please clear medical document upload karein."
                        )
                    )

                else:

                    status.update(
                        label="Could not extract any lab values or medicines.",
                        state="error",
                        expanded=False,
                    )

                    st.warning(
                        "Document se lab values ya medicines extract nahi ho sakin. "
                        "Please ek clearer image/PDF upload karein, ya report ka text "
                        "paste karein. Extracted fields ko hamesha original document se verify karein."
                    )

                    technical = (parsed.get("extraction_warning") or "").strip()
                    if technical:
                        st.caption(f"Technical details: {technical}")

                st.stop()

            # STEP 3: AUDITOR AGENT

            st.write(
                "🩺 **Agent 2:** Checking clinical data and safety..."
            )

            audited = audit_clinical_data(
                parsed_data=parsed,
                api_key=active_groq_key,
            )

            # STEP 4: EDUCATOR AGENT

            st.write(
                "🌐 **Agent 3:** Generating bilingual guidance..."
            )

            edu = generate_patient_education(
                parsed_data=parsed,
                audited_data=audited,
                urdu_script_mode=urdu_mode,
                api_key=active_groq_key,
            )

            # SAVE RESULTS

            st.session_state.parsed_data = parsed
            st.session_state.audited_data = audited
            st.session_state.education_data = edu

            st.session_state.chat_history = []

            status.update(
                label="Analysis completed successfully!",
                state="complete",
                expanded=False
            )

    except Exception as exc:

        st.error(friendly_error_message(exc))

        with st.expander("Technical details"):
            st.code(str(exc))


# ============================================================
# 10. DISPLAY ANALYSIS RESULTS
# ============================================================

if (
    st.session_state.parsed_data
    and st.session_state.audited_data
    and st.session_state.education_data
):

    parsed = st.session_state.parsed_data
    audited = st.session_state.audited_data
    edu = st.session_state.education_data

    st.divider()

    st.markdown("### 📊 Medical Analysis Results")

    # EXTRACTION WARNING

    warning_text = (parsed.get("extraction_warning") or "").strip()
    spelling_uncertain = bool(parsed.get("spelling_uncertain", False))

    if warning_text:

        st.info(
            f"⚠️ **Extraction Note:** "
            f"{warning_text}"
        )

    triage = audited.get(
        "overall_triage_level",
        "Prompt Doctor Review"
    )

    parser_src = parsed.get(
        "parser_source",
        "unknown"
    )

    # OVERVIEW METRICS

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Review Urgency",
            triage
        )

    with metric2:

        st.metric(
            "Document Type",
            parsed.get("document_type", "Unknown")
        )

    with metric3:

        st.metric(
            "Parser Source",
            parser_src
        )

    # HIGH-RISK CHECK

    high_risk_keywords = (
        "benzodiazepine",
        "lorazepam",
        "clonazepam",
        "ativan",
        "rivotril",
        "antipsychotic",
        "quetiapine",
        "qutipin",
        "sizodon",
        "sedation",
        "polypharmacy",
        "cns depression",
    )

    audit_blob = json.dumps(audited).lower()

    if any(k in audit_blob for k in high_risk_keywords):

        st.error(
            "🛡️ **Human-in-the-Loop Safety Check:** "
            "A potentially high-risk psychiatric/sedative "
            "combination was detected. Verify every medicine "
            "name, strength and timing with a licensed "
            "psychiatrist or pharmacist."
        )

    # RESULTS TABS

    tab1, tab2, tab3 = st.tabs([
        "🌐 Bilingual Summary",
        "🔬 Clinical & Medication Audit",
        "❓ Doctor Questions & Tips",
    ])

    # --------------------------------------------------------
    # TAB 1: BILINGUAL SUMMARY
    # --------------------------------------------------------

    with tab1:

        c1, c2 = st.columns(2, gap="large")

        with c1:

            st.subheader("🇬🇧 English Summary")

            st.write(
                edu.get("english_summary", "")
            )

        with c2:

            st.subheader(
                f"🇵🇰 Urdu Summary ({urdu_mode})"
            )

            st.write(
                edu.get("urdu_summary", "")
            )

        with st.expander("View Extracted Structured Data (JSON)"):

            st.json(parsed)

    # --------------------------------------------------------
    # TAB 2: CLINICAL AUDIT
    # --------------------------------------------------------

    with tab2:

        st.subheader("🧪 Lab Test Findings")

        lab_findings = build_lab_table(audited, parsed)

        if lab_findings:

            st.dataframe(
                lab_findings,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.caption(
                "No lab test values detected in this document."
            )

        st.divider()

        st.subheader("💊 Medications & Timing / Cautions")

        if spelling_uncertain or warning_text:

            st.caption(
                "🔍 Verify medicine spellings against the original "
                "prescription before relying on dosage or interaction notes."
            )

        med_findings = audited.get("medication_findings", [])

        if med_findings:

            for med in med_findings:

                name = med.get(
                    "medicine_name",
                    "Unknown Medicine"
                )

                purpose = med.get("general_purpose", "")
                timing = med.get("timing_and_caution", "")

                with st.container(border=True):

                    if spelling_uncertain:
                        st.markdown(
                            f"**💊 {name}**  `⚠️ Verify spelling`"
                        )
                    else:
                        st.markdown(f"**💊 {name}**")

                    if purpose:
                        st.write(f"**Purpose:** {purpose}")

                    if timing:
                        st.write(f"**Timing & Caution:** {timing}")

        else:

            st.caption(
                "No medications detected in this document."
            )

        st.divider()

        col_a, col_b = st.columns(2, gap="large")

        with col_a:

            st.subheader(
                "⚠️ Potential Interactions & Cautions"
            )

            interactions = audited.get(
                "potential_interactions",
                []
            )

            if interactions:

                for item in interactions:
                    st.markdown(f"- {item}")

            else:

                st.caption(
                    "No specific multi-drug interactions flagged."
                )

        with col_b:

            st.subheader("🚨 Red Flags / Prompt Care")

            red_flags = audited.get(
                "red_flags_and_urgency",
                []
            )

            if red_flags:

                for flag in red_flags:
                    st.markdown(f"- {flag}")

            else:

                st.caption(
                    "No urgent red flags highlighted."
                )

    # --------------------------------------------------------
    # TAB 3: DOCTOR QUESTIONS & TIPS
    # --------------------------------------------------------

    with tab3:

        st.subheader("❓ Questions to Ask Your Doctor")

        questions = edu.get(
            "questions_for_doctor",
            []
        )

        for idx, question in enumerate(questions, start=1):

            st.markdown(f"**{idx}.** {question}")

        st.divider()

        st.subheader("🥗 Lifestyle & Diet Discussion Points")

        tips = edu.get(
            "lifestyle_and_diet_points",
            []
        )

        for tip in tips:
            st.markdown(f"- {tip}")

        st.caption(
            edu.get("disclaimer_reminder", "")
        )

        st.divider()

        summary_txt = build_downloadable_summary(
            parsed,
            audited,
            edu
        )

        st.download_button(
            label="⬇️ Download Medical Summary (.txt)",
            data=summary_txt,
            file_name="CureSight_AI_Summary.txt",
            mime="text/plain",
            use_container_width=True,
        )



# ============================================================
# 11. FLOATING AI CHAT ASSISTANT
# ============================================================

with st.container(key="cs_chat_widget"):

    # --------------------------------------------------------
    # CLOSED CHAT: FLOATING ICON
    # --------------------------------------------------------

    if not st.session_state.chat_open:

        st.markdown(
            '<span class="cs-chat-closed-marker"></span>',
            unsafe_allow_html=True
        )

        if st.button(
                "🗨️",
                key="floating_chat_open",
                help="Open CureSight AI Assistant",
                use_container_width=True
        ):

            st.session_state.chat_open = True
            st.rerun()

    # --------------------------------------------------------
    # OPEN CHAT WINDOW
    # --------------------------------------------------------

    else:

        # CHAT HEADER

        head1, head2 = st.columns([4, 1])

        with head1:

            st.markdown(
                '<div class="cs-floating-title">'
                '💬 CureSight AI Assistant'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="cs-floating-subtitle">'
                'Medical Report & Prescription Q&A'
                '</div>',
                unsafe_allow_html=True
            )

        with head2:

            if st.button(
                "✕",
                key="floating_chat_close",
                help="Close chat"
            ):

                st.session_state.chat_open = False
                st.rerun()

        st.divider()

        # CLEAR CONVERSATION

        if st.button(
            "🗑️ Clear Conversation",
            key="floating_chat_clear",
            use_container_width=True
        ):

            st.session_state.chat_history = []
            st.rerun()

        # DOCUMENT STATUS

        has_doc = bool(
            st.session_state.parsed_data
            or st.session_state.audited_data
        )

        if not has_doc:

            st.caption(
                "Analyze a report to ask document-related questions."
            )

        else:

            st.caption(
                "Your analyzed medical report is available for questions."
            )

        # ----------------------------------------------------
        # SCROLLABLE CHAT HISTORY
        # ----------------------------------------------------

        with st.container(
            height=230,
            key="cs_chat_messages"
        ):

            # INITIAL WELCOME MESSAGE

            if not st.session_state.chat_history:

                with st.chat_message("assistant"):

                    st.write(
                        "👋 Hello! I am CureSight AI Assistant."
                    )

                    st.write(
                        "You can ask me about your lab results, "
                        "medications, possible cautions and "
                        "questions to discuss with your doctor."
                    )

            # DISPLAY CONVERSATION

            for msg in st.session_state.chat_history:

                role = (
                    "user"
                    if msg.get("role") == "user"
                    else "assistant"
                )

                with st.chat_message(role):

                    st.markdown(
                        msg.get("content", "")
                    )

        # ----------------------------------------------------
        # CHAT INPUT FORM
        # ----------------------------------------------------

        with st.form(
            key="floating_chat_form",
            clear_on_submit=True
        ):

            user_q = st.text_input(
                "Ask CureSight AI",
                placeholder="Type your question...",
                label_visibility="collapsed"
            )

            send_q = st.form_submit_button(
                "➤ Send",
                use_container_width=True
            )

        # ----------------------------------------------------
        # PROCESS USER MESSAGE
        # ----------------------------------------------------

        if send_q and user_q and user_q.strip():

            clean_q = user_q.strip()

            st.session_state.chat_history.append({
                "role": "user",
                "content": clean_q
            })

            # CHECK API KEY

            if not active_groq_key:

                reply = (
                    "GROQ_API_KEY is missing in .env "
                    "or Streamlit Secrets."
                )

            else:

                try:

                    reply = answer_report_question(
                        question=clean_q,

                        parsed_data=(
                            st.session_state.parsed_data or {}
                        ),

                        audited_data=(
                            st.session_state.audited_data or {}
                        ),

                        chat_history=(
                            st.session_state.chat_history
                        ),

                        urdu_script_mode=urdu_mode,

                        api_key=active_groq_key,
                    )

                except Exception as exc:

                    reply = friendly_error_message(exc)

            # SAVE ASSISTANT RESPONSE

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": reply
            })

            st.rerun()

# ============================================================
# 12. FOOTER
# ============================================================

st.divider()

st.caption(
    "🩺 CureSight AI | Multi-Agent Medical Report Assistant "
    "| Educational Use Only"
)