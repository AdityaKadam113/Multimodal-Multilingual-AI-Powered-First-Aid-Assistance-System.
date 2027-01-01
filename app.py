"""
First Aid Guide AI — Unified Streamlit Application
Place this file in the project root beside:
  create_memory_with_llm.py, emergency_detection.py,
  predict_image.py, voice_assistant.py, .env,
  vectorstore/db_faiss/, models/injury_classifier.keras, models/class_names.json,
  phaltan_taluka_hospitals.csv.

Run:
  streamlit run app.py

This is an educational prototype, not a medical diagnostic tool.
For life-threatening emergencies in India, call 112 immediately.
"""


import uuid
from database import get_messages, save_message

import json
import math
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="First Aid Guide AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------- Optional project modules --------------------------
# Keep optional imports inside helpers so a missing optional dependency does not
# prevent the other app sections from opening.
def get_rag():
    """
    Load the user's existing create_memory_with_llm.py module.
    That module exposes `llm`, `db`, and `ask_question(question)`.
    """
    import create_memory_with_llm as memory

    if not hasattr(memory, "ask_question"):
        raise RuntimeError(
            "create_memory_with_llm.py must expose ask_question(question)."
        )

    db = getattr(memory, "db", None)
    llm = getattr(memory, "llm", None)
    if db is None:
        raise RuntimeError(
            "FAISS database is unavailable. Run create_memory_for_llm.py first."
        )
    if llm is None:
        raise RuntimeError(
            "Groq LLM is unavailable. Check GROQ_API_KEY in your .env file."
        )

    def answer_question(_llm, vector_db, question):
        docs = vector_db.similarity_search(question, k=3)
        answer = memory.ask_question(question)
        return str(answer), docs

    return llm, db, answer_question


@st.cache_resource(show_spinner=False)
def cached_rag():
    """Cache the existing LLM and FAISS vector database between reruns."""
    return get_rag()


def screen_text(text):
    from emergency_detection import screen_emergency
    return screen_emergency(text)


def run_rag(question):
    llm, db, answer_question = cached_rag()
    answer, sources = answer_question(llm, db, question)
    return str(answer), sources


def source_label(source):
    if hasattr(source, "metadata"):
        meta = source.metadata or {}
        filename = meta.get("source_file") or meta.get("source") or meta.get("file_path") or "Knowledge base"
        page = meta.get("page_number")
        if page is None and meta.get("page") is not None:
            try:
                page = int(meta["page"]) + 1
            except (TypeError, ValueError):
                page = meta["page"]
        return f"{filename}" + (f", page {page}" if page is not None else "")
    if isinstance(source, dict):
        filename = source.get("source_file") or source.get("source") or source.get("file_path") or "Knowledge base"
        page = source.get("page_number", source.get("page"))
        return f"{filename}" + (f", page {page}" if page is not None else "")
    return str(source)


def show_sources(sources):
    if sources:
        with st.expander("📚 Sources"):
            seen = set()
            for source in sources:
                label = source_label(source)
                if label not in seen:
                    st.write(f"- {label}")
                    seen.add(label)


# -------------------------- UI styling and safety -----------------------------
st.markdown(
    """
    <style>
    :root {
        --navy: #102a43;
        --teal: #087f8c;
        --mint: #dff7f2;
        --ink: #172b4d;
        --muted: #62748a;
        --line: #e3eaf1;
        --surface: #ffffff;
    }
    .stApp { background: #f5f8fb; color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(245,248,251,.92); }
    .block-container { max-width: 1440px; padding-top: 1.2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #102a43; }
    [data-testid="stSidebar"] * { color: #edf7ff; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { color: #edf7ff; }
    [data-testid="stSidebar"] hr { border-color: #35516b; }
    .brand-row { display:flex; align-items:center; gap:12px; margin: 0 0 16px 0; }
    .brand-mark {
        width:48px; height:48px; display:flex; align-items:center; justify-content:center;
        border-radius:15px; background:linear-gradient(135deg,#0b8793,#39b7a5);
        font-size:25px; box-shadow:0 8px 22px rgba(8,127,140,.20);
    }
    .brand-name { font-size:24px; font-weight:800; letter-spacing:-.7px; color:#102a43; line-height:1.15; }
    .brand-tag { color:#62748a; font-size:12px; margin-top:4px; letter-spacing:.3px; }
    .hero {
        padding: 34px 36px; border-radius: 24px; position:relative; overflow:hidden;
        background: linear-gradient(115deg,#102a43 0%,#115e69 68%,#138b89 100%);
        color: white; border: 1px solid #28606c; margin-bottom: 20px;
        box-shadow: 0 14px 34px rgba(16,42,67,.12);
    }
    .hero:after { content:"+"; position:absolute; right:40px; top:-70px; font-size:280px; line-height:1; color:rgba(255,255,255,.055); font-weight:200; }
    .hero h1 { color:white; font-size: clamp(30px,4vw,46px); letter-spacing:-1.5px; margin:0 0 10px 0; }
    .hero p { color:#d8edf1; font-size:16px; max-width:720px; line-height:1.65; margin-bottom:0; }
    .eyebrow { text-transform:uppercase; letter-spacing:2px; font-size:11px; font-weight:800; color:#9be7dc; margin-bottom:10px; }
    .section-heading { font-size:25px; font-weight:800; letter-spacing:-.6px; color:#102a43; margin: 8px 0 4px; }
    .section-subtitle { color:#62748a; margin-bottom:18px; font-size:14px; }
    .feature-card {
        background:#fff; border:1px solid #e3eaf1; border-radius:18px;
        padding:20px 20px 14px; min-height:165px; margin-bottom:8px;
        box-shadow:0 4px 15px rgba(16,42,67,.035); transition:all .18s ease;
    }
    .feature-card:hover { border-color:#91d8d3; box-shadow:0 9px 24px rgba(16,42,67,.08); transform:translateY(-2px); }
    .feature-icon { font-size:27px; margin-bottom:10px; }
    .feature-title { font-size:17px; font-weight:750; color:#102a43; margin-bottom:6px; }
    .feature-description { color:#62748a; font-size:13px; line-height:1.5; min-height:39px; }
    .feature-tag { display:inline-block; margin-top:10px; font-size:11px; font-weight:700; color:#087f8c; background:#e5f7f4; padding:5px 9px; border-radius:20px; }
    div.stButton > button {
        border-radius:11px; border:1px solid #d6e3ec; font-weight:700;
        min-height:43px; transition:all .15s ease;
    }
    div.stButton > button[kind="primary"] {
        background:linear-gradient(100deg,#087f8c,#119b91); border:0; color:white;
    }
    div.stButton > button:hover { border-color:#087f8c; color:#087f8c; }
    div.stButton > button[kind="primary"]:hover { color:white; filter:brightness(1.05); }
    [data-testid="stMetric"] { background:white; border:1px solid #e3eaf1; padding:15px; border-radius:15px; }
    [data-testid="stVerticalBlockBorderWrapper"] { border-radius:16px; border-color:#e3eaf1; background:rgba(255,255,255,.78); }
    .trust-strip { background:#e8f7f5; border:1px solid #c8ebe5; color:#155e63; border-radius:13px; padding:13px 16px; font-size:13px; margin:12px 0 20px; }
    .footer-note { color:#75869a; font-size:12px; text-align:center; padding-top:8px; }
    @media (max-width: 700px) {
        .hero { padding:24px 22px; }
        .hero:after { right:-25px; font-size:180px; }
        .block-container { padding-left:1rem; padding-right:1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="brand-row">
      <div class="brand-mark">✚</div>
      <div>
        <div class="brand-name">First Aid Guide <span style="color:#087f8c">AI</span></div>
        <div class="brand-tag">SMARTER FIRST RESPONSE · CLEARER NEXT STEPS</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.error(
    "🚨 LIFE-THREATENING EMERGENCY? Call 112 in India immediately. "
    "Do not wait for this app, an AI answer, or an image assessment."
)
st.link_button("📞 Call Emergency Number 112", "tel:112")

# -------------------------- Sidebar/navigation --------------------------------
sections = [
    "🏠 Home",
    "💬 First-Aid Chatbot",
    "🩺 Symptom & Care Guidance",
    "🖼️ Image Injury Assessment",
    "🎙️ Voice Assistant",
    "🌍 Multilingual Assistant",
    "📚 First-Aid Library",
    "🏥 Nearby Hospital Finder",
    "🚨 Emergency Contacts",
    "📊 Knowledge Evaluation",
]

def go_to_section(target):
    st.session_state["nav_section"] = target

with st.sidebar:
    st.markdown("## ✚ First Aid Guide AI")
    st.caption("Your first-response companion")
    st.divider()
    section = st.radio(
        "Explore",
        sections,
        key="nav_section",
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**LANGUAGES**")
    st.caption("English · हिंदी · मराठी")
    st.markdown("**SAFETY FIRST**")
    st.caption("Educational support only. This app cannot diagnose or rule out an emergency.")
    st.link_button("📞 Emergency services · 112", "tel:112", use_container_width=True)

# -------------------------- Home ----------------------------------------------
if section == "🏠 Home":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">YOUR DIGITAL FIRST-AID COMPANION</div>
          <h1>Help starts with<br>the right next step.</h1>
          <p>Access practical first-aid information, emergency screening, voice and multilingual support,
          injury-image assessment, and nearby hospital search — all from one place.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="trust-strip">⚕️ <b>Important:</b> First Aid Guide AI is an educational prototype, not a medical diagnostic tool. '
        'For a life-threatening emergency in India, call <b>112</b> immediately.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">What do you need help with?</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Choose any tool below to open it directly. Every feature is accessible from this home page.</div>', unsafe_allow_html=True)

    # Ordered by the user's preferred workflow: chatbot, multilingual, image,
    # emergency contacts, then the remaining tools.
    cards = [
        ("💬", "First-Aid Chatbot", "Ask questions, explore first-aid guidance and continue with follow-up questions.", "Ask the assistant", "💬 First-Aid Chatbot", "AI ASSISTANT"),
        ("🌍", "Multilingual Assistant", "Ask in English, Hindi or Marathi and receive guidance in your preferred language.", "Choose language", "🌍 Multilingual Assistant", "3 LANGUAGES"),
        ("🖼️", "Image Injury Assessment", "Upload an image to view a possible visual injury category and related guidance.", "Assess an image", "🖼️ Image Injury Assessment", "IMAGE AI"),
        ("🚨", "Emergency Contacts", "Save trusted contacts, call them, and prepare an emergency SMS.", "Manage contacts", "🚨 Emergency Contacts", "QUICK ACCESS"),
        ("🩺", "Symptom & Care Guidance", "Describe a situation and review conservative emergency-screening guidance.", "Review symptoms", "🩺 Symptom & Care Guidance", "QUICK SCREENING"),
        ("📚", "First-Aid Library", "Explore topics including burns, choking, bleeding, stroke and more.", "Browse library", "📚 First-Aid Library", "LEARN"),
        ("🏥", "Nearby Hospital Finder", "Search mapped hospitals around a city, locality or postcode.", "Find hospitals", "🏥 Nearby Hospital Finder", "LOCATION SEARCH"),
        ("📊", "Knowledge Evaluation", "Experimentally review an answer for relevance and faithfulness to retrieved sources.", "Evaluate answers", "📊 Knowledge Evaluation", "DEVELOPER TOOL"),
    ]

    for row_start in range(0, len(cards), 3):
        row = cards[row_start:row_start + 3]
        cols = st.columns(3, gap="medium")
        for col, (icon, title, description, button_label, target, tag) in zip(cols, row):
            with col:
                st.markdown(
                    f'<div class="feature-card"><div class="feature-icon">{icon}</div>'
                    f'<div class="feature-title">{title}</div>'
                    f'<div class="feature-description">{description}</div>'
                    f'<div class="feature-tag">{tag}</div></div>',
                    unsafe_allow_html=True,
                )
                st.button(
                    button_label,
                    key=f"home_open_{row_start}_{target}",
                    use_container_width=True,
                    on_click=go_to_section,
                    args=(target,),
                )

    st.markdown("---")
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("### Built for clearer next steps")
        st.write("Use the knowledge assistant for educational information, the library to explore common first-aid topics, or the hospital finder to look up mapped facilities.")
    with right:
        st.markdown("### Emergency shortcut")
        st.error("If someone is unconscious, is not breathing normally, has severe bleeding, or may be in immediate danger, call 112 now.")
        st.link_button("Call 112 now", "tel:112", use_container_width=True)
    st.markdown('<div class="footer-note">First Aid Guide AI · Educational prototype · Always follow emergency-dispatcher and qualified medical-professional instructions.</div>', unsafe_allow_html=True)

# -------------------------- Conversational RAG chatbot ------------------------
# -------------------------- Conversational RAG chatbot ------------------------
elif section == "💬 First-Aid Chatbot":
    st.subheader("💬 Conversational First-Aid Assistant")
    st.caption("Ask a question and then ask follow-up questions. Conversation history is kept in this browser session.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    col_a, col_b = st.columns([1, 5])
    with col_a:
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                show_sources(msg["sources"])

    question = st.chat_input("Ask a first-aid question...")
    if question:
        try:
            emergency = screen_text(question)
        except Exception:
            emergency = None

        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Always show emergency warnings when detected, but still retrieve first-aid
        # guidance so the user receives useful next steps as well.
        if emergency and emergency.get("emergency"):
            warning = (
                f"🚨 Potential {emergency.get('level', 'urgent').upper()} warning.\\n\\n"
                f"{emergency.get('message', '')}\\n\\n"
                "If someone may be in immediate danger, call 112 now. "
                "This keyword screen is not a diagnosis and cannot rule out an emergency."
            )
            with st.chat_message("assistant"):
                st.error(warning)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": warning, "sources": []}
            )

        # Do not skip the RAG answer just because an emergency keyword was detected.
        try:
            llm, db, answer_question = cached_rag()
            history = st.session_state.chat_history[-7:]
            history_text = "\\n".join(
                f"{m['role']}: {m['content']}" for m in history
                if m["role"] in {"user", "assistant"}
            )
            if history_text:
                prompt = (
                    "Rewrite the latest first-aid question as a standalone question using "
                    "the recent conversation. Do not answer it or invent facts.\\n\\n"
                    f"Conversation:\\n{history_text}\\n\\nLatest question:\\n{question}"
                )
                rewritten = str(llm.invoke(prompt).content).strip()
            else:
                rewritten = question

            with st.spinner("Searching the first-aid knowledge base..."):
                answer, sources = answer_question(llm, db, rewritten)

            answer = str(answer)
            with st.chat_message("assistant"):
                st.markdown(answer)
                show_sources(sources)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as exc:
            error_message = (
                "I couldn't retrieve first-aid guidance. Check that your GROQ_API_KEY "
                "is set in .env, your FAISS vector database exists, and the required "
                f"packages are installed. Technical details: {exc}"
            )
            with st.chat_message("assistant"):
                st.error(error_message)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": error_message, "sources": []}
            )


# -------------------------- Symptom and professional care ---------------------
elif section == "🩺 Symptom & Care Guidance":
    st.subheader("🩺 Symptom Assessment & Professional Care Guidance")
    st.write("Describe the situation. This is conservative keyword screening, not medical triage or diagnosis.")
    with st.form("symptom_care_form"):
        situation = st.text_area("Describe symptoms or injury", height=130, placeholder="Describe what happened, symptoms and when they began...")
        breathing = st.selectbox("Is the person breathing normally?", ["Not sure", "Yes", "No"])
        responsive = st.selectbox("Is the person awake and responding normally?", ["Not sure", "Yes", "No"])
        worsening = st.radio("Are symptoms severe, sudden, or getting worse?", ["Not sure", "No", "Yes"], horizontal=True)
        submitted = st.form_submit_button("Assess care guidance", use_container_width=True)
        get_guidance = st.form_submit_button("Assess and retrieve first-aid guidance", use_container_width=True)

    if submitted or get_guidance:
        if not situation.strip():
            st.warning("Describe the situation. If someone may be in immediate danger, call 112.")
        else:
            screening_text = situation.strip()
            if breathing == "No":
                screening_text += " The person is not breathing normally."
            if responsive == "No":
                screening_text += " The person is unresponsive."
            if worsening == "Yes":
                screening_text += " The symptoms are severe or worsening."
            try:
                result = screen_text(screening_text)
                if breathing == "No" or responsive == "No" or (result.get("emergency") and result.get("level") == "critical"):
                    st.error("🔴 POTENTIAL LIFE-THREATENING EMERGENCY — Call 112 immediately and follow the call handler's instructions.")
                elif result.get("emergency") or worsening == "Yes" or breathing == "Not sure" or responsive == "Not sure":
                    st.warning("🟠 Prompt professional assessment may be needed. If the person deteriorates or may be in immediate danger, call 112.")
                else:
                    st.info("⚠️ No critical emergency pattern was identified. This is NOT an all-clear; seek medical advice if symptoms persist, worsen or concern you.")
                st.write(result.get("message", ""))
                st.caption(result.get("disclaimer", "Keyword screening is incomplete and cannot rule out an emergency."))
                with st.expander("Screening details"):
                    st.write("Detected categories:", result.get("categories", []))
                st.markdown("#### Recommended next steps")
                st.write("- Follow appropriate first-aid instructions from a reliable source.")
                st.write("- Seek professional assessment for serious, persistent or worsening symptoms.")
                st.write("- Do not delay emergency assistance.")
            except Exception as exc:
                st.error(f"Emergency screening module could not be loaded: {exc}")

            if get_guidance:
                try:
                    with st.spinner("Retrieving relevant first-aid guidance..."):
                        answer, sources = run_rag(
                            "Reported symptoms or injury: " + screening_text +
                            "\nProvide relevant first-aid guidance grounded in the First Aid Guide source. "
                            "Do not diagnose. Include actions to avoid and when to seek professional care."
                        )
                    st.markdown(answer)
                    show_sources(sources)
                except Exception as exc:
                    st.error(f"Could not retrieve guidance: {exc}")

# -------------------------- Image injury assessment ---------------------------
elif section == "🖼️ Image Injury Assessment":
    st.subheader("🖼️ Image-Based Injury Assessment")
    st.warning(
        "The image model can be wrong. Its score is a model score, not a medical "
        "probability or diagnosis. Do not use an image prediction to decide whether "
        "emergency care is needed."
    )
    uploaded = st.file_uploader(
        "Upload an injury image", type=["jpg", "jpeg", "png", "webp"]
    )
    symptoms = st.text_area(
        "Describe symptoms or how the injury happened",
        key="image_symptoms",
        placeholder="For example: when it happened, pain, bleeding, or swelling...",
    )
    if st.button("Assess image", type="primary"):
        if uploaded is None:
            st.warning("Please upload an image.")
        else:
            image_path = None
            try:
                # predict_image.py expects a filesystem path, so save the upload temporarily.
                with tempfile.NamedTemporaryFile(
                    suffix=Path(uploaded.name).suffix or ".jpg", delete=False
                ) as tmp:
                    tmp.write(uploaded.getvalue())
                    image_path = tmp.name

                with st.spinner("Analyzing the image..."):
                    from predict_image import predict_injury
                    result = predict_injury(image_path)

                category = result.get("category")
                raw_prediction = result.get("raw_prediction", "Uncertain")
                score = float(result.get("score", 0.0))
                needs_review = bool(result.get("needs_review", False))

                st.markdown("### Possible visual category")
                if needs_review or not category:
                    st.warning(
                        f"Prediction uncertain. The model's top category was "
                        f"**{raw_prediction}**, but it should not be relied on."
                    )
                else:
                    st.write(f"**{category.replace('_', ' ').title()}**")

                st.metric(
                    "Model score (not a medical probability)",
                    f"{score * 100:.1f}%"
                )
                st.caption(
                    "This model score is not clinically validated and does not "
                    "measure injury severity."
                )

                if symptoms.strip():
                    try:
                        emergency = screen_text(symptoms)
                    except Exception:
                        emergency = None
                    if emergency and emergency.get("emergency"):
                        st.error(
                            "Potential emergency warning: "
                            + str(emergency.get("message", ""))
                        )
                        st.error("For a life-threatening emergency in India, call 112.")

                st.markdown("### First-aid guidance")
                guidance_query = (
                    f"Provide first-aid guidance for a possible visual injury category: "
                    f"{category or raw_prediction}. "
                    f"User's description: {symptoms.strip() or 'No additional symptoms provided.'} "
                    "Use the First Aid Guide knowledge base. Give simple, conservative "
                    "steps, what not to do, and when to seek professional care. "
                    "Do not diagnose; state if the retrieved source is insufficient."
                )
                with st.spinner("Retrieving guidance from the first-aid knowledge base..."):
                    answer, sources = run_rag(guidance_query)
                st.markdown(answer)
                show_sources(sources)
            except Exception as exc:
                st.error(
                    "Image assessment failed. Check that models/injury_classifier.keras, "
                    "models/class_names.json, TensorFlow and Pillow are available. "
                    f"Details: {exc}"
                )
            finally:
                if image_path:
                    Path(image_path).unlink(missing_ok=True)

# -------------------------- Voice assistant ----------------------------------
elif section == "🎙️ Voice Assistant":
    st.subheader("🎙️ Multilingual Voice First-Aid Assistant")
    st.write(
        "Speak your first-aid question in English, Hindi or Marathi. "
        "The app transcribes your speech, retrieves guidance and reads the answer aloud."
    )
    st.error("For a life-threatening emergency in India, call 112 immediately.")

    language_options = {
        "English": {"code": "en", "tts": "en"},
        "हिंदी": {"code": "hi", "tts": "hi"},
        "मराठी": {"code": "mr", "tts": "mr"},
    }
    selected_language = st.selectbox(
        "Question and answer language",
        list(language_options.keys()),
        key="voice_assistant_language",
    )
    duration = st.slider(
        "Recording duration (seconds)", min_value=4, max_value=20,
        value=8, step=2, key="voice_recording_duration",
    )
    st.caption(
        "Allow microphone access and speak clearly after pressing Record. "
        "Recording uses the microphone connected to the computer running Streamlit."
    )

    if st.button("🎤 Record and get first-aid guidance", type="primary"):
        voice_module = None
        recorded_path = None
        response_path = None
        try:
            with st.spinner("Loading speech recognition model..."):
                import importlib
                voice_module = importlib.import_module("voice_assessment")

            with st.spinner(f"Recording for {duration} seconds..."):
                recorded_path = voice_module.record_audio(duration=duration)

            lang_code = language_options[selected_language]["code"]
            with st.spinner("Transcribing your question..."):
                question, detected_language = voice_module.speech_to_text(
                    recorded_path, language=lang_code
                )

            if not question.strip():
                st.warning("No speech was detected. Please try again and speak clearly.")
            else:
                st.markdown("#### Your question")
                st.write(question)
                st.caption(
                    f"Selected language: {selected_language} · "
                    f"Detected language: {detected_language or 'not detected'}"
                )

                answer_language = {
                    "English": "English",
                    "हिंदी": "Hindi",
                    "मराठी": "Marathi",
                }[selected_language]
                with st.spinner("Retrieving first-aid guidance..."):
                    answer = voice_module.get_rag_response(
                        question, response_language=answer_language
                    )

                st.markdown("#### First-aid guidance")
                st.markdown(answer)
                st.caption(
                    "Educational information only. This assistant cannot diagnose "
                    "or rule out an emergency."
                )

                with st.spinner("Preparing spoken response..."):
                    response_path = voice_module.text_to_speech(
                        answer, language=language_options[selected_language]["tts"]
                    )
                st.markdown("#### Listen to the answer")
                audio_bytes = Path(response_path).read_bytes()
                st.audio(audio_bytes, format="audio/mp3")

        except Exception as exc:
            st.error(
                "Voice assistant could not complete the assessment. Check that "
                "voice_assessment.py, the microphone, Whisper, gTTS, pygame's "
                "audio dependencies, and the RAG configuration are available. "
                f"Details: {exc}"
            )
        finally:
            for temporary_path in (recorded_path, response_path):
                if temporary_path:
                    try:
                        Path(temporary_path).unlink(missing_ok=True)
                    except OSError:
                        pass

# -------------------------- Multilingual assistant ----------------------------
elif section == "🌍 Multilingual Assistant":
    st.subheader("🌍 Multilingual First-Aid Assistant")
    language = st.selectbox("Preferred answer language", ["English", "हिंदी", "मराठी"], key="multi_language")
    language_name = {"हिंदी": "Hindi", "मराठी": "Marathi"}
    question = st.text_area("Enter your question", placeholder="Describe the injury or emergency...")
    if st.button("Get multilingual guidance", type="primary"):
        if not question.strip():
            st.warning("Enter a question.")
        else:
            try:
                llm, db, answer_question = cached_rag()
                with st.spinner("Translating, retrieving guidance and preparing the answer..."):
                    if language != "English":
                        translated_question = llm.invoke(
                            f"Translate this first-aid question into English faithfully. Do not answer it or add facts. Return only the translation:\n{question}"
                        ).content
                        query = str(translated_question).strip()
                    else:
                        query = question
                    try:
                        emergency = screen_text(question)
                    except Exception:
                        emergency = None
                    answer, sources = answer_question(llm, db, query)
                    answer = str(answer)
                    if language != "English":
                        answer = str(llm.invoke(
                            f"Translate this first-aid information into {language_name[language]}. "
                            "Preserve all warnings, uncertainty, and emergency instructions. Do not add procedures, diagnoses, medicines or doses. "
                            f"Return only the translation:\n\n{answer}"
                        ).content).strip()
                if emergency and emergency.get("emergency"):
                    st.error("Potential emergency warning: " + str(emergency.get("message", "")))
                    st.error("For a life-threatening emergency in India, call 112 immediately.")
                st.markdown(answer)
                show_sources(sources)
            except Exception as exc:
                st.error(f"Multilingual response failed: {exc}")

# -------------------------- First-aid library ---------------------------------
elif section == "📚 First-Aid Library":
    st.subheader("📚 First-Aid Library")
    st.caption("Choose a predefined topic below to retrieve relevant guidance from your First Aid Guide knowledge base.")

    library_topics = {
        "Thermal Burns": {
            "icon": "🔥",
            "description": "First aid for burns caused by heat.",
            "question": "Explain immediate first aid for thermal burns, what not to do, and when to seek medical help.",
        },
        "Choking": {
            "icon": "🫁",
            "description": "Guidance for a possible choking emergency.",
            "question": "Explain first aid for choking, distinguishing adults, children and infants where appropriate. Include emergency warning signs.",
        },
        "Cardiac Arrest": {
            "icon": "❤️",
            "description": "Emergency guidance for cardiac arrest.",
            "question": "Explain immediate emergency actions for suspected cardiac arrest, including calling emergency services and following dispatcher instructions.",
        },
        "Stroke": {
            "icon": "🧠",
            "description": "Recognize possible stroke warning signs.",
            "question": "Explain possible stroke warning signs, immediate actions and the importance of urgent emergency care.",
        },
        "Heart Attack": {
            "icon": "💓",
            "description": "Guidance for possible heart attack symptoms.",
            "question": "Explain warning signs of a possible heart attack and immediate actions to take.",
        },
        "Severe Bleeding": {
            "icon": "🩸",
            "description": "First aid for severe bleeding and injuries.",
            "question": "Explain immediate first aid for severe external bleeding and when emergency assistance is required.",
        },
        "Seizures": {
            "icon": "🩺",
            "description": "Protect someone having a seizure.",
            "question": "Explain seizure first aid, how to protect the person from injury, and when emergency help is needed.",
        },
        "Snakebite": {
            "icon": "🐍",
            "description": "Immediate steps after a suspected snakebite.",
            "question": "Explain immediate first aid for a suspected snakebite, dangerous actions to avoid and urgent medical care.",
        },
        "Heatstroke": {
            "icon": "🌡️",
            "description": "Recognize and respond to heatstroke.",
            "question": "Explain immediate first aid for suspected heatstroke and when emergency assistance is required.",
        },
        "Poisoning": {
            "icon": "☠️",
            "description": "What to do in a suspected poisoning.",
            "question": "Explain immediate actions for suspected poisoning, including actions to avoid and when to seek emergency help.",
        },
        "Electric Shock": {
            "icon": "⚡",
            "description": "Safety steps after an electric shock.",
            "question": "Explain immediate safety measures and first aid following electric shock.",
        },
        "Cuts and Wounds": {
            "icon": "🩹",
            "description": "Care for cuts, wounds and bleeding.",
            "question": "Explain first aid for cuts and wounds, bleeding control, cleaning and when to seek medical care.",
        },
    }

    search_query = st.text_input(
        "🔎 Search First Aid Library",
        placeholder="Search burns, choking, snakebite...",
        key="library_search",
    )

    filtered_topics = {
        name: details
        for name, details in library_topics.items()
        if search_query.strip().lower() in name.lower()
        or search_query.strip().lower() in details["description"].lower()
    }

    st.markdown("---")
    st.markdown("## Explore First-Aid Topics")

    if not filtered_topics:
        st.info("No matching topics found. Try a different search.")
    else:
        topic_items = list(filtered_topics.items())
        for row_start in range(0, len(topic_items), 3):
            columns = st.columns(3, gap="medium")
            for col, (topic, details) in zip(columns, topic_items[row_start:row_start + 3]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"### {details['icon']} {topic}")
                        st.write(details["description"])
                        if st.button(
                            "View Guide",
                            key=f"library_view_{topic}",
                            use_container_width=True,
                            type="secondary",
                        ):
                            st.session_state["selected_library_topic"] = topic

    selected_topic = st.session_state.get("selected_library_topic")
    if selected_topic in library_topics:
        st.markdown("---")
        details = library_topics[selected_topic]
        st.markdown(f"## {details['icon']} {selected_topic}")
        st.caption("Guidance is retrieved from your First Aid Guide knowledge base.")
        if st.button("Load first-aid instructions", type="primary", key="load_selected_library_guide"):
            try:
                with st.spinner(f"Retrieving guidance for {selected_topic}..."):
                    answer, sources = run_rag(
                        f"{details['question']} "
                        "Use the First Aid Guide knowledge base. Give clear immediate steps, "
                        "what not to do, warning signs and when to seek professional care. "
                        "Do not diagnose. If the retrieved source is insufficient, say so. "
                        "For life-threatening emergencies in India, tell the user to call 112."
                    )
                st.markdown(answer)
                show_sources(sources)
            except Exception as exc:
                st.error(
                    "Unable to retrieve the guide. Check your GROQ_API_KEY, FAISS database "
                    f"and required dependencies. Details: {exc}"
                )

# -------------------------- Nearby hospital finder ----------------------------
elif section == "🏥 Nearby Hospital Finder":
    st.subheader("🏥 Nearby Hospital Finder")
    st.error(
        "Do not delay emergency care while searching. "
        "For a life-threatening emergency in India, call 112."
    )
    st.link_button("📞 Call 112", "tel:112")
    st.caption(
        "Hospital records are loaded from your local Phaltan Taluka CSV dataset. "
        "Please verify contact details and emergency services before travelling."
    )

    hospital_csv = BASE_DIR / "phaltan_taluka_hospitals.csv"
    if not hospital_csv.exists():
        st.warning(
            f"Hospital dataset not found: {hospital_csv.name}. "
            "Place this CSV in the same folder as app.py."
        )
    else:
        try:
            hospital_df = pd.read_csv(hospital_csv)
            hospital_df.columns = hospital_df.columns.str.strip()

            # Support the common column-name variations used by the supplied script.
            aliases = {
                "Hospital Name": ["Hospital Name", "hospital_name", "Name"],
                "Address": ["Address", "address", "Location"],
                "Pincode": ["Pincode", "PIN Code", "Pin Code", "Pincode "],
                "Phone Number": ["Phone Number", "Phone", "Contact Number", "Mobile"],
                "Type of Hospital": ["Type of Hospital", "Type of Hospitals", "Hospital Type", "Type"],
            }
            rename_map = {}
            for standard, options in aliases.items():
                for option in options:
                    if option in hospital_df.columns:
                        rename_map[option] = standard
                        break
            hospital_df = hospital_df.rename(columns=rename_map)

            required = ["Hospital Name", "Address"]
            missing = [col for col in required if col not in hospital_df.columns]
            if missing:
                st.error(
                    "Hospital CSV is missing required column(s): "
                    + ", ".join(missing)
                    + ". Check the header row in phaltan_taluka_hospitals.csv."
                )
            else:
                for col in ["Pincode", "Phone Number", "Type of Hospital"]:
                    if col not in hospital_df.columns:
                        hospital_df[col] = ""
                hospital_df = hospital_df.fillna("")
                hospital_df = hospital_df.drop_duplicates(
                    subset=["Hospital Name", "Address"]
                ).reset_index(drop=True)

                category_values = sorted(
                    value for value in hospital_df["Type of Hospital"].astype(str).str.strip().unique()
                    if value
                )
                category_options = ["All"] + category_values

                stat_a, stat_b = st.columns(2)
                stat_a.metric("Hospitals in dataset", len(hospital_df))
                stat_b.metric("Hospital categories", len(category_values))

                with st.form("local_hospital_search_form"):
                    hospital_search_text = st.text_input(
                        "Hospital name, address or PIN code",
                        placeholder="e.g. Phaltan or 415523",
                    )
                    hospital_category = st.selectbox(
                        "Hospital category", category_options
                    )
                    search_submitted = st.form_submit_button(
                        "Search hospitals", use_container_width=True
                    )

                if "local_hospital_results" not in st.session_state:
                    st.session_state["local_hospital_results"] = hospital_df.copy()

                if search_submitted:
                    results = hospital_df.copy()
                    query = hospital_search_text.strip().lower()
                    if query:
                        searchable = (
                            results["Hospital Name"].astype(str) + " "
                            + results["Address"].astype(str) + " "
                            + results["Pincode"].astype(str) + " "
                            + results["Type of Hospital"].astype(str)
                        ).str.lower()
                        results = results[searchable.str.contains(re.escape(query), na=False)]
                    if hospital_category != "All":
                        results = results[
                            results["Type of Hospital"].astype(str).str.strip().str.lower()
                            == hospital_category.lower()
                        ]
                    st.session_state["local_hospital_results"] = results.reset_index(drop=True)

                hospital_results = st.session_state["local_hospital_results"]
                st.subheader(f"🏥 Search Results ({len(hospital_results)})")

                if hospital_results.empty:
                    st.info("No hospitals found. Try another name, locality, PIN code or category.")
                else:
                    for _, hospital in hospital_results.iterrows():
                        name = str(hospital.get("Hospital Name", "")).strip() or "Hospital"
                        address = str(hospital.get("Address", "")).strip()
                        phone = str(hospital.get("Phone Number", "")).strip()
                        pincode = str(hospital.get("Pincode", "")).strip()
                        hospital_type = str(hospital.get("Type of Hospital", "")).strip()

                        with st.container(border=True):
                            st.markdown(f"### 🏥 {name}")
                            st.write(f"**Hospital type:** {hospital_type or 'Not available'}")
                            st.write(f"**Address:** {address or 'Not available'}")
                            st.write(f"**PIN code:** {pincode or 'Not available'}")

                            if phone and phone.lower() not in {"nan", "unknown", "not available", "none"}:
                                st.write(f"**Phone:** {phone}")
                                if re.fullmatch(r"[0-9+() -]+", phone):
                                    st.link_button("📞 Call hospital", f"tel:{phone}")
                            else:
                                st.write("**Phone:** Not available")

                            maps_query = quote(f"{name}, {address}")
                            st.link_button(
                                "📍 Find on Google Maps",
                                f"https://www.google.com/maps/search/?api=1&query={maps_query}",
                            )

                st.caption(
                    "This search uses your local CSV and does not calculate the nearest hospital "
                    "by distance. Dataset details have not been independently verified."
                )
        except Exception as exc:
            st.error(f"Could not load the hospital dataset. Details: {exc}")

# -------------------------- Emergency contacts -------------------------------
elif section == "🚨 Emergency Contacts":
    st.subheader("🚨 Emergency Contact Center")
    st.error("For a life-threatening emergency in India, call 112 immediately. Do not wait to prepare a message.")
    st.link_button("📞 Call 112", "tel:112")
    contact_file = BASE_DIR / "emergency_contacts.json"

    def load_contacts():
        if not contact_file.exists():
            return []
        try:
            data = json.loads(contact_file.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def save_contacts(contacts):
        contact_file.write_text(json.dumps(contacts, indent=4, ensure_ascii=False), encoding="utf-8")

    contacts = load_contacts()
    with st.form("add_emergency_contact", clear_on_submit=True):
        name = st.text_input("Contact name")
        relationship = st.selectbox("Relationship", ["Family", "Friend", "Guardian", "Doctor", "Other"])
        phone = st.text_input("Phone number")
        add = st.form_submit_button("Add emergency contact", use_container_width=True)
    if add:
        cleaned_name, cleaned_phone = name.strip(), phone.strip()
        valid_phone = re.fullmatch(r"\+?[0-9][0-9\s()-]{5,18}", cleaned_phone)
        if not cleaned_name:
            st.error("Enter the contact's name.")
        elif not valid_phone:
            st.error("Enter a valid-looking phone number.")
        elif any(c.get("phone") == cleaned_phone for c in contacts):
            st.warning("This phone number is already saved.")
        else:
            contacts.append({"name": cleaned_name, "relationship": relationship, "phone": cleaned_phone})
            try:
                save_contacts(contacts)
                st.success("Contact added.")
                st.rerun()
            except OSError as exc:
                st.error(f"Could not save contacts: {exc}")

    st.markdown("### Saved contacts")
    contacts = load_contacts()
    if not contacts:
        st.info("No contacts saved yet.")
    for i, contact in enumerate(contacts):
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            with c1:
                st.write(f"**{contact.get('name', 'Contact')}** — {contact.get('relationship', 'Other')}")
                st.write(contact.get("phone", ""))
                number = re.sub(r"[\s()-]", "", contact.get("phone", ""))
                st.link_button("Call contact", f"tel:{number}")
            with c2:
                if st.button("Delete", key=f"delete_contact_{i}"):
                    contacts.pop(i)
                    save_contacts(contacts)
                    st.rerun()

    st.markdown("### Prepare an emergency alert")
    contacts = load_contacts()
    if contacts:
        chosen = st.selectbox("Choose a contact", [f"{c.get('name')} ({c.get('phone')})" for c in contacts])
        situation = st.text_area("Describe the situation", placeholder="I need help because...")
        if st.button("Prepare SMS message"):
            selected = contacts[[f"{c.get('name')} ({c.get('phone')})" for c in contacts].index(chosen)]
            message = (
                f"EMERGENCY ALERT\nHello {selected.get('name', '')},\n"
                f"I may need assistance.\nSituation: {situation.strip() or 'Help needed'}\n"
                "If there is immediate danger, contact emergency services."
            )
            st.session_state["prepared_sms"] = message
            st.session_state["prepared_sms_phone"] = re.sub(r"[\s()-]", "", selected.get("phone", ""))
        if st.session_state.get("prepared_sms"):
            st.text_area("Review your message before sending", st.session_state["prepared_sms"], disabled=True)
            sms_url = f"sms:{st.session_state.get('prepared_sms_phone', '')}?body={quote(st.session_state['prepared_sms'])}"
            st.link_button("Open SMS application", sms_url)
            st.caption("Your device/browser must support SMS links. You must review and send the message yourself; delivery is not confirmed.")
    else:
        st.info("Add a trusted contact to prepare an alert.")

# -------------------------- Knowledge evaluation ------------------------------
elif section == "📊 Knowledge Evaluation":
    st.subheader("📊 First-Aid Knowledge Evaluation")
    st.caption("Experimental LLM evaluation of relevance and faithfulness to retrieved text. It is not a clinical safety validation.")
    question = st.text_area("Enter a first-aid question", placeholder="What should I do for a minor cut?")
    if st.button("Generate and evaluate answer", type="primary"):
        if not question.strip():
            st.warning("Enter a question.")
        else:
            try:
                llm, db, answer_question = cached_rag()
                with st.spinner("Retrieving evidence and evaluating the answer..."):
                    docs = db.similarity_search(question, k=4)
                    answer, sources = answer_question(llm, db, question)
                    context = "\n\n".join(doc.page_content for doc in docs)
                    prompt = f"""
Evaluate the following first-aid chatbot answer for educational testing only.
Score 0 to 5 for (1) relevance to the question and (2) faithfulness to retrieved context.
Briefly justify each score. Do not call this a medical safety certification.

Question: {question}
Retrieved context:
{context}
Answer:
{answer}
"""
                    evaluation = llm.invoke(prompt)
                st.markdown("### Generated answer")
                st.markdown(str(answer))
                st.markdown("### Experimental evaluation")
                st.write(str(getattr(evaluation, "content", evaluation)))
                show_sources(sources)
            except Exception as exc:
                st.error(f"Evaluation failed. Check Groq configuration and the FAISS database. Details: {exc}")

st.divider()
st.caption(
    "First Aid Guide AI is an educational prototype, not a diagnosis or a substitute for professional medical care. "
    "Emergency screening may miss emergencies. In India, call 112 for life-threatening emergencies."
)
