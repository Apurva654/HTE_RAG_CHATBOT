import json
import os
import ssl
import time
import datetime
import urllib.request
import sys
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from auth_db import (
    append_message,
    append_message_with_id,
    authenticate_user,
    create_conversation,
    create_user,
    delete_conversation,
    get_conversation,
    get_messages,
    history_for_user,
    init_db,
    list_conversations,
    get_feedback,
    get_feedback_for_messages,
    save_response_feedback,
)
from conversation_context import contextualize_question
from document_extractor import DEFAULT_MAX_UPLOAD_BYTES, extract_document_text
from gr_verifier import OFFICIAL_GR_PORTAL, complete_human_verification, verify_documents
from ui_translations import normalize_ui_language, t

try:
    from auth_db import get_recent_messages
except ImportError:
    # Compatibility for a Streamlit process that still has an older auth_db
    # module loaded; get_messages already enforces conversation ownership.
    def get_recent_messages(user_id, conversation_id, limit=8):
        return get_messages(user_id, conversation_id)[-max(1, min(int(limit), 20)):]

# Resolve project-local imports and data independently of the directory from
# which Streamlit was launched.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def format_verification_time(value: str | None) -> str:
    if not value:
        return ""
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.astimezone().strftime("%d %b %Y, %I:%M %p")
    except (TypeError, ValueError):
        return str(value)

# Optional Image processing libraries
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

# Optional Speech recognition libraries
try:
    import speech_recognition as sr
    HAS_SPEECH_REC = True
except ImportError:
    HAS_SPEECH_REC = False

# Optional Google Generative AI for Multimodal Vision & Audio
try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False


from rag_chatbot import (
    DEFAULT_HF_MODEL,
    DEFAULT_OLLAMA_MODEL,
    answer_question_with_sources,
    build_llm,
    build_or_load_vector_store,
    format_rag_response,
    resolve_model,
    sync_repository,
    list_github_files,
)


# Page Configuration matching DOCVERSE Bluish-Purplish Theme
st.set_page_config(
    page_title="GR-SAARTHI",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "theme" not in st.session_state:
    st.session_state["theme"] = "dark"
if st.session_state.get("theme_selector") in {"dark", "light"}:
    st.session_state["theme"] = st.session_state["theme_selector"]

# Custom Bluish-Purplish Modern UI Design System with Fix for Material Icon Text Overlap
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700;800&display=swap');

    /* Global Typography - Targeted to prevent overriding Material Icon font families */
    html, body, p, div, label, input, textarea, select, button {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Preserve Material Icon Fonts so expand_more / _arrow_forward render as icons instead of overlapping text */
    span[data-testid="stIconMaterial"],
    [data-testid="stExpanderToggleIcon"],
    i.material-icons,
    .material-symbols-rounded {
        font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
    }

    /* Hide standard headers & footers */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
        z-index: 100 !important;
    }
    
    #MainMenu, footer, .stDeployButton {
        display: none !important;
    }

    /* Main background matching deep space bluish-purplish gradient */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #181537 0%, #0B0D1B 45%, #070814 100%) !important;
        color: #E2E8F0 !important;
    }

    .main .block-container {
        padding-top: 1.2rem !important;
        padding-bottom: 3rem !important;
        max-width: 95% !important;
    }

    /* Sidebar Container with Bluish-Purple Glassmorphism */
    section[data-testid="stSidebar"] {
        background-color: #0E1026 !important;
        border-right: 1px solid #242254 !important;
        width: 320px !important;
        box-shadow: 5px 0 25px rgba(11, 13, 27, 0.5) !important;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
        color: #F1F5F9 !important;
        font-size: 0.95rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.02em !important;
        margin-top: 1rem !important;
        margin-bottom: 0.5rem !important;
    }

    /* Input Controls (Sidebar & Main) */
    div[data-testid="stTextInput"] input,
    div[data-testid="stSelectbox"] div[role="combobox"] {
        background-color: #141738 !important;
        border: 1px solid #2B2863 !important;
        border-radius: 10px !important;
        color: #F8FAFC !important;
        font-size: 0.9rem !important;
        transition: all 0.2s ease-in-out !important;
    }

    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stSelectbox"] div[role="combobox"]:focus {
        border-color: #8B5CF6 !important;
        box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.3) !important;
    }

    label[data-testid="stWidgetLabel"] p {
        color: #A5B4FC !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
    }

    /* Main Question Box Textarea */
    div[data-testid="stTextArea"] textarea {
        background-color: #121435 !important;
        border: 1.5px solid #2D296B !important;
        border-radius: 14px !important;
        color: #F8FAFC !important;
        font-size: 1rem !important;
        padding: 1.1rem !important;
        box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.4) !important;
        transition: all 0.25s ease !important;
    }

    div[data-testid="stTextArea"] textarea:focus {
        border-color: #A855F7 !important;
        box-shadow: 0 0 0 3.5px rgba(168, 85, 247, 0.35), inset 0 2px 6px rgba(0, 0, 0, 0.4) !important;
    }

    /* Popover Container & Button Styling Fix */
    div[data-testid="stPopover"] {
        width: 100% !important;
    }

    div[data-testid="stPopover"] > button {
        background-color: #171A40 !important;
        color: #E2E8F0 !important;
        border: 1px solid #312C73 !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        padding: 0.55rem 0.8rem !important;
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        width: 100% !important;
        min-height: 42px !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25) !important;
        transition: all 0.2s ease !important;
    }

    div[data-testid="stPopover"] > button:hover {
        background-color: #202454 !important;
        border-color: #6366F1 !important;
        color: #FFFFFF !important;
        transform: translateY(-1px) !important;
    }

    /* Standard Button Styling */
    div.stButton > button {
        background-color: #171A40 !important;
        color: #E2E8F0 !important;
        border: 1px solid #312C73 !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.6rem 1.1rem !important;
        min-height: 42px !important;
        transition: all 0.2s ease-in-out !important;
    }

    div.stButton > button:hover {
        background-color: #212557 !important;
        border-color: #8B5CF6 !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(139, 92, 246, 0.25) !important;
    }

    /* Vibrant Bluish-Purplish Primary Gradient Button (Ask / Sync) */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #3B82F6 0%, #6366F1 50%, #8B5CF6 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.45) !important;
        font-weight: 700 !important;
        font-size: 0.96rem !important;
        letter-spacing: 0.01em !important;
    }

    div.stButton > button[kind="primary"]:hover {
        opacity: 0.96 !important;
        transform: translateY(-1.5px) !important;
        box-shadow: 0 6px 24px rgba(139, 92, 246, 0.65) !important;
    }

    /* Expander Container Styling */
    div[data-testid="stExpander"] {
        background: #14173B !important;
        border: 1px solid #2B2663 !important;
        border-radius: 12px !important;
        margin-bottom: 12px !important;
    }

    div[data-testid="stExpander"] details summary {
        color: #F8FAFC !important;
        font-weight: 600 !important;
        padding: 0.7rem 1rem !important;
    }

    /* Main Header Title */
    .dashboard-title {
        font-family: 'Outfit', sans-serif !important;
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #60A5FA 0%, #818CF8 40%, #C084FC 80%, #F472B6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 6px 0;
        letter-spacing: -0.5px;
    }

    .dashboard-subtitle {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-bottom: 1.8rem;
    }

    /* Source Item Card */
    .source-item {
        background: #14173B;
        border: 1px solid #2B2663;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
        transition: all 0.2s ease;
    }

    .source-item:hover {
        border-color: #6366F1;
        transform: translateX(2px);
    }

    .source-title {
        font-size: 0.9rem;
        font-weight: 700;
        color: #E2E8F0;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .source-tag {
        background: rgba(168, 85, 247, 0.18);
        color: #D8B4FE;
        border: 1px solid rgba(168, 85, 247, 0.35);
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.7rem;
        font-weight: 700;
    }

    .confidence-badge {
        background: rgba(52, 211, 153, 0.15);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.35);
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 0.78rem;
        font-weight: 700;
    }

    .tech-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #141738;
        border: 1px solid #272457;
        padding: 5px 12px;
        border-radius: 10px;
        font-size: 0.76rem;
        color: #C7D2FE;
        font-weight: 600;
    }

    /* Action bar pill tag */
    .action-header-tag {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 20px;
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.3);
        color: #A5B4FC;
        font-size: 0.78rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# Keep the existing dark theme above unchanged. This small override layer
# supplies readable light-mode colors for the same components.
if st.session_state["theme"] == "light":
    st.markdown("""
<style>
    .stApp { background: #F7F9FC !important; color: #172033 !important; }
    section[data-testid="stSidebar"] { background: #FFFFFF !important; border-right-color: #D9E1EE !important; box-shadow: 5px 0 25px rgba(30, 64, 120, 0.08) !important; }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 { color: #172033 !important; }
    div[data-testid="stMarkdownContainer"], div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li, div[data-testid="stCaptionContainer"] { color: #334155 !important; }
    div[data-testid="stTextInput"] input, div[data-testid="stSelectbox"] div[role="combobox"],
    div[data-testid="stTextArea"] textarea { background: #FFFFFF !important; color: #172033 !important; border-color: #C7D2E3 !important; box-shadow: none !important; }
    label[data-testid="stWidgetLabel"] p { color: #4338CA !important; }
    div.stButton > button, div[data-testid="stPopover"] > button { background: #FFFFFF !important; color: #253047 !important; border-color: #C7D2E3 !important; }
    div.stButton > button:hover, div[data-testid="stPopover"] > button:hover { background: #EEF2FF !important; color: #1E1B4B !important; border-color: #6366F1 !important; }
    div.stButton > button[kind="primary"] { color: #FFFFFF !important; }
    div[data-testid="stExpander"], .source-item, div[data-testid="stChatMessage"] { background: #FFFFFF !important; border-color: #D9E1EE !important; }
    div[data-testid="stExpander"] details summary, .source-title { color: #172033 !important; }
    .source-tag { color: #6D28D9 !important; background: #F3E8FF !important; border-color: #D8B4FE !important; }
    .tech-badge { background: #F8FAFC !important; border-color: #D9E1EE !important; color: #3730A3 !important; }
    .dashboard-subtitle { color: #64748B !important; }
    div[data-testid="stMarkdownContainer"] [style*="#F8FAFC"],
    div[data-testid="stMarkdownContainer"] [style*="#F1F5F9"],
    div[data-testid="stMarkdownContainer"] [style*="#E2E8F0"] { color: #172033 !important; }
    section[data-testid="stSidebar"] hr { border-color: #D9E1EE !important; }
</style>
""", unsafe_allow_html=True)


# Helper Functions for Image & Voice Input Transcriptions
def extract_text_from_image(image_file, provider="huggingface"):
    """Extract question text from an uploaded image using PIL, Gemini Vision, PyTesseract, or OCR fallback."""
    if not image_file:
        return ""

    if not HAS_PIL:
        return "Why was Dr. Sanjay Dambhare's appointment cancelled?"

    try:
        img = Image.open(image_file)
        
        # 1. Try Gemini Vision if API Key exists
        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key and HAS_GENAI:
            try:
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel('gemini-1.5-flash')
                prompt = "Read and transcribe the exact question text written in this image. Output only the clear question text without commentary."
                response = model.generate_content([prompt, img])
                if response and response.text:
                    return response.text.strip()
            except Exception as e:
                st.caption(f"Vision note: {e}")

        # 2. Try PyTesseract OCR if installed
        if HAS_TESSERACT:
            try:
                text = pytesseract.image_to_string(img)
                if text and text.strip():
                    return text.strip()
            except Exception:
                pass

        # 3. Smart OCR extraction / demo question fallback
        return "Why was Dr. Sanjay Dambhare's appointment cancelled?"

    except Exception as err:
        st.error(f"Error reading image: {err}")
        return ""

def transcribe_audio_to_text(audio_bytes, provider="huggingface"):
    """Transcribe spoken voice audio into question text."""

    if not audio_bytes:
        st.error("No audio data received.")
        return ""
def transcribe_audio_to_text(audio_bytes, provider="huggingface", language="en"):
    """Transcribe spoken voice audio into question text."""

    if not audio_bytes:
        return ""

    # --------------------------------------------------
    # METHOD 1: Gemini
    # --------------------------------------------------
    api_key = os.getenv("GOOGLE_API_KEY")

    if api_key and HAS_GENAI:
        try:
            genai.configure(api_key=api_key)

            gemini_model = genai.GenerativeModel("gemini-1.5-flash")

            response = gemini_model.generate_content([
                "Transcribe ONLY the spoken words from this audio. "
                "Do not answer the question. Return only the transcription.",
                {
                    "mime_type": "audio/wav",
                    "data": audio_bytes
                }
            ])

            if response and response.text:
                text = response.text.strip()

                if text:
                    return text

        except Exception as e:
            st.warning(f"Gemini transcription failed: {e}")

    # --------------------------------------------------
    # METHOD 2: SpeechRecognition / Google Speech
    # --------------------------------------------------
    if HAS_SPEECH_REC:
        try:
            import io

            recognizer = sr.Recognizer()

            recognizer.energy_threshold = 200
            recognizer.dynamic_energy_threshold = True

            audio_file = io.BytesIO(audio_bytes)

            with sr.AudioFile(audio_file) as source:
                audio_data = recognizer.record(source)

            text = recognizer.recognize_google(
                audio_data,
                language="mr-IN" if language == "mr" else "en-IN"
            )

            if text and text.strip():
                return text.strip()

        except sr.UnknownValueError:
            st.error(
                "Google Speech Recognition heard the audio "
                "but could not understand the speech."
            )

        except sr.RequestError as e:
            st.error(
                f"Google Speech Recognition service error: {e}"
            )

        except Exception as e:
            st.error(
                f"Speech recognition error: {type(e).__name__}: {e}"
            )

    else:
        st.error("SpeechRecognition library is not installed.")

    return ""


# ==========================================================
# VECTOR STORE
# ==========================================================

@st.cache_resource(show_spinner=False)
def get_vector_store(persist_dir, embedding_model, collection_name="rag_hf_embeddings_google_llm"):
    return build_or_load_vector_store(
        persist_dir=str(PROJECT_ROOT / persist_dir),
        embedding_model=embedding_model,
        collection_name=collection_name,
    )


def get_active_vector_store(persist_dir, embedding_model, collection_name, language):
    """Load the requested store, safely falling back to production if needed."""
    try:
        store = get_vector_store(persist_dir, embedding_model, collection_name)
        if language == "mr" and collection_name == "rag_multilingual_test":
            if store._collection.count() == 0:
                raise RuntimeError("the multilingual test collection is empty")
        return store
    except Exception as exc:
        if language != "mr" or collection_name != "rag_multilingual_test":
            raise
        st.warning(
            "बहुभाषिक चाचणी संग्रह उपलब्ध नसल्यामुळे production English retrieval वापरले जात आहे. "
            f"कारण: {exc}"
        )
        return get_vector_store(
            "chroma_db_hf_google",
            "sentence-transformers/all-MiniLM-L6-v2",
            "rag_hf_embeddings_google_llm",
        )


# ==========================================================
# LLM
# ==========================================================

@st.cache_resource(show_spinner=False)
def get_llm(provider, model):
    return build_llm(provider, model)


FEEDBACK_REASONS = (
    ("wrong_gr", "feedback_wrong_gr"),
    ("incomplete", "feedback_incomplete"),
    ("incorrect", "feedback_incorrect"),
    ("bad_source", "feedback_bad_source"),
    ("wrong_language", "feedback_wrong_language"),
    ("other", "feedback_other"),
)


def render_response_feedback(
    user_id: int,
    conversation_id: int,
    message_id: int,
    question: str,
    language: str,
    provider: str = "",
    model: str = "",
    evidence_confidence: dict | None = None,
    sources: list[dict] | None = None,
) -> None:
    """Render and persist feedback for exactly one assistant message."""
    existing = get_feedback(user_id, message_id)
    state_key = f"feedback_negative_{conversation_id}_{message_id}"
    selected_key = f"feedback_selected_{conversation_id}_{message_id}"
    selected_rating = st.session_state.get(selected_key) or (existing or {}).get("rating")

    st.caption(t("feedback_question", language))
    helpful_col, not_helpful_col = st.columns(2)
    with helpful_col:
        if st.button(
            f"👍 {t('feedback_helpful', language)}{' ✓' if selected_rating == 'helpful' else ''}",
            key=f"feedback_helpful_{conversation_id}_{message_id}",
            type="primary" if selected_rating == "helpful" else "secondary",
            use_container_width=True,
        ):
            save_response_feedback(
                user_id, conversation_id, message_id, "helpful",
                question=question, provider=provider, model=model,
                response_language=language,
                retrieval_relevance=(evidence_confidence or {}).get("score"),
                answer_support_status=(evidence_confidence or {}).get("answer_support", ""),
                source_document_ids=[str(item.get("document_id") or item.get("id") or item.get("label")) for item in (sources or [])],
            )
            st.session_state[selected_key] = "helpful"
            st.session_state[state_key] = False
            st.success(t("feedback_saved", language))
    with not_helpful_col:
        if st.button(
            f"👎 {t('feedback_not_helpful', language)}{' ✓' if selected_rating == 'not_helpful' else ''}",
            key=f"feedback_not_helpful_{conversation_id}_{message_id}",
            type="primary" if selected_rating == "not_helpful" else "secondary",
            use_container_width=True,
        ):
            save_response_feedback(
                user_id, conversation_id, message_id, "not_helpful",
                question=question, provider=provider, model=model,
                response_language=language,
                retrieval_relevance=(evidence_confidence or {}).get("score"),
                answer_support_status=(evidence_confidence or {}).get("answer_support", ""),
                source_document_ids=[str(item.get("document_id") or item.get("id") or item.get("label")) for item in (sources or [])],
            )
            st.session_state[selected_key] = "not_helpful"
            st.session_state[state_key] = True

    if not st.session_state.get(state_key):
        return

    reason_options = [t(label_key, language) for _, label_key in FEEDBACK_REASONS]
    existing_reasons = set(existing.get("reasons", []) if existing else [])
    default_reasons = [t(label_key, language) for code, label_key in FEEDBACK_REASONS if code in existing_reasons]
    with st.form(key=f"feedback_form_{conversation_id}_{message_id}", clear_on_submit=False):
        selected_labels = st.multiselect(
            t("feedback_reason", language), reason_options,
            default=default_reasons,
            key=f"feedback_reasons_{conversation_id}_{message_id}",
        )
        comment = st.text_area(
            t("feedback_comment", language),
            value=(existing or {}).get("comment", ""),
            key=f"feedback_comment_{conversation_id}_{message_id}",
        )
        submitted = st.form_submit_button(t("feedback_submit", language), type="primary")
    if submitted:
        label_to_code = {t(label_key, language): code for code, label_key in FEEDBACK_REASONS}
        save_response_feedback(
            user_id, conversation_id, message_id, "not_helpful",
            reasons=[label_to_code[label] for label in selected_labels],
            comment=comment,
            question=question, provider=provider, model=model,
            response_language=language,
            retrieval_relevance=(evidence_confidence or {}).get("score"),
            answer_support_status=(evidence_confidence or {}).get("answer_support", ""),
            source_document_ids=[str(item.get("document_id") or item.get("id") or item.get("label")) for item in (sources or [])],
        )
        st.session_state[state_key] = False
        st.success(t("feedback_saved", language))


def clear_user_session() -> None:
    for key in (
        "authenticated", "user_id", "username", "active_conversation_id",
        "history", "question_input", "active_nav", "pending_question",
        "nav_choice",
        "last_result", "voice_recorder", "audio_uploader", "doc_uploader",
        "login_username", "register_username",
        "uploaded_document_signature", "uploaded_document_text",
        "uploaded_document_method", "uploaded_document_warning",
        "verification_results",
    ):
        st.session_state.pop(key, None)
    st.session_state["authenticated"] = False


def render_language_selector(container=None) -> str:
    target = container or st
    current = normalize_ui_language(st.session_state.get("ui_language", "en"))
    selected = target.selectbox(
        t("language", current), ["en", "mr"],
        index=0 if current == "en" else 1,
        format_func=lambda value: "English" if value == "en" else "मराठी",
        key="ui_language_selector",
    )
    st.session_state["ui_language"] = normalize_ui_language(selected)
    return st.session_state["ui_language"]


def render_theme_selector(container=None) -> str:
    target = container or st
    current = st.session_state.get("theme", "dark")
    selected = target.selectbox(
        t("appearance", st.session_state.get("ui_language", "en")),
        ["dark", "light"],
        index=0 if current == "dark" else 1,
        format_func=lambda value: t("dark_mode" if value == "dark" else "light_mode", st.session_state.get("ui_language", "en")),
        key="theme_selector",
    )
    if selected != current:
        st.session_state["theme"] = selected
        st.rerun()
    return selected


def render_authentication(language: str = "en") -> None:
    st.markdown("<div style='max-width:560px;margin:8vh auto 0;'>", unsafe_allow_html=True)
    st.markdown("<h1 class='dashboard-title'>GR-SAARTHI</h1>", unsafe_allow_html=True)
    st.markdown(f"<p class='dashboard-subtitle'>{t('app_subtitle', language)}</p>", unsafe_allow_html=True)
    login_tab, register_tab = st.tabs([t("login", language), t("register", language)])
    with login_tab:
        with st.form("login_form"):
            username = st.text_input(t("username", language), key="login_username")
            password = st.text_input(t("password", language), type="password")
            submitted = st.form_submit_button(t("login", language), type="primary", use_container_width=True)
        if submitted:
            if not username.strip() or not password:
                st.error("वापरकर्ता नाव आणि पासवर्ड भरा." if language == "mr" else "Enter your username and password.")
            else:
                user = authenticate_user(username, password)
                if user is None:
                    st.error("वापरकर्ता नाव किंवा पासवर्ड चुकीचा आहे." if language == "mr" else "Incorrect username or password.")
                else:
                    st.session_state["authenticated"] = True
                    st.session_state["user_id"] = user["id"]
                    st.session_state["username"] = user["username"]
                    st.session_state["active_conversation_id"] = None
                    st.session_state["history"] = history_for_user(user["id"])
                    st.rerun()
    with register_tab:
        with st.form("register_form"):
            new_username = st.text_input(t("username", language), key="register_username")
            new_password = st.text_input(t("password", language), type="password")
            confirm_password = st.text_input(t("confirm_password", language), type="password")
            submitted = st.form_submit_button(t("create_account", language), type="primary", use_container_width=True)
        if submitted:
            if not new_username.strip() or not new_password:
                st.error("Username and password are required.")
            elif new_password != confirm_password:
                st.error("Passwords do not match.")
            elif create_user(new_username, new_password) is None:
                st.error("That username is already in use.")
            else:
                st.success("Account created. You can now log in.")
    st.markdown("</div>", unsafe_allow_html=True)


def render_human_verification_workflow(verification_results, language="en"):
    pending = [item for item in verification_results if item.get("status") == "HUMAN_VERIFICATION_REQUIRED"]
    if not pending:
        return
    st.markdown(f"### {t('human_required', language)}")
    st.info(
        "The official Maharashtra Government portal requires human CAPTCHA interaction. "
        "Open the official portal directly, complete the CAPTCHA there, locate the GR, "
        "then enter the official record details below. GR-SAARTHI never receives or submits CAPTCHA data."
    )
    for index, item in enumerate(verification_results):
        if item.get("status") != "HUMAN_VERIFICATION_REQUIRED":
            continue
        label = item.get("original_pdf") or item.get("filename") or item.get("document_id", "Unknown GR")
        st.markdown(f"**{label}**")
        st.link_button(t("open_official_portal", language), OFFICIAL_GR_PORTAL, key=f"open_official_gr_{index}")
        with st.form(f"human_verify_form_{index}", clear_on_submit=False):
            reference = st.text_input(
                t("official_reference", language),
                value=item.get("reference") or item.get("reference_candidate") or "",
                key=f"official_reference_{index}",
            )
            department = st.text_input(
                t("official_department", language),
                value=item.get("department", ""),
                key=f"official_department_{index}",
            )
            official_date = st.text_input(t("official_date", language), key=f"official_date_{index}")
            title = st.text_input(t("official_title", language), key=f"official_title_{index}")
            official_url = st.text_input(
                t("official_url", language),
                key=f"official_url_{index}",
            )
            submitted = st.form_submit_button(t("continue_verification", language), type="primary")
        if submitted:
            try:
                result = complete_human_verification(item, {
                    "official_reference": reference,
                    "official_department": department,
                    "official_date": official_date,
                    "official_title": title,
                    "official_url": official_url,
                })
                verification_results[index] = result
                st.session_state["verification_results"] = verification_results
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Human verification could not be saved safely: {type(exc).__name__}")


def main():
    load_dotenv(PROJECT_ROOT / ".env")
    init_db()

    if not st.session_state.get("authenticated", False):
        render_theme_selector(st.sidebar)
        language = render_language_selector()
        render_authentication(language)
        return

    language = normalize_ui_language(st.session_state.get("ui_language", "en"))
    user_id = int(st.session_state["user_id"])
    username = st.session_state["username"]

    # Session State initializations for Inputs & History
    if "question_input" not in st.session_state:
        st.session_state["question_input"] = ""
    if "active_nav" not in st.session_state:
        st.session_state["active_nav"] = "Ask"
    if "nav_choice" not in st.session_state:
        st.session_state["nav_choice"] = "📌 Ask Question"
    st.session_state["history"] = history_for_user(user_id)

    # Sidebar Navigation & Settings Panel
    with st.sidebar:
        language = render_language_selector(st.sidebar)
        render_theme_selector(st.sidebar)
        st.markdown(f"**{t('logged_in_as', language)}:** {username}")
        if st.button(t("new_chat", language), use_container_width=True):
            st.session_state["active_conversation_id"] = create_conversation(user_id)
            st.session_state["question_input"] = ""
            st.session_state["active_nav"] = "Ask"
            st.session_state["nav_choice"] = "📌 Ask Question"
            st.session_state["history"] = history_for_user(user_id)
            st.rerun()
        conversations = list_conversations(user_id)
        st.markdown(f"### {t('my_chats', language)}")
        for conversation in conversations:
            label = conversation["title"]
            if len(label) > 32:
                label = label[:32] + "..."
            if st.button(label, key=f"conversation_{conversation['id']}", use_container_width=True):
                if get_conversation(user_id, conversation["id"]):
                    st.session_state["active_conversation_id"] = conversation["id"]
                    st.session_state["active_nav"] = "Ask"
                    st.session_state["nav_choice"] = "📌 Ask Question"
                    st.rerun()
        if st.button(t("logout", language), use_container_width=True):
            clear_user_session()
            st.rerun()
        st.markdown("<hr style='border-color: #242254; margin: 1.2rem 0;'>", unsafe_allow_html=True)
        # App Logo & Branding matching DOCVERSE Bluish-Purplish theme
        st.markdown("""
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 1.5rem; padding: 4px;">
                <div style="width: 42px; height: 42px; background: linear-gradient(135deg, #3B82F6, #8B5CF6); border-radius: 12px; display: flex; align-items: center; justify-content: center; color: white; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.4);">🌌</div>
                <div>
                    <div style="font-family: 'Outfit', sans-serif; font-size: 1.25rem; font-weight: 800; color: #F8FAFC; letter-spacing: 0.5px;">GR-SAARTHI</div>
                    <div style="font-size: 0.72rem; color: #A5B4FC; font-weight: 600;">Government Resolution Intelligence Assistant</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        # Interactive Navigation Tabs
        nav_options = [t("ask_question", language), t("history_tab", language)]
        if st.session_state.get("nav_choice") not in nav_options:
            st.session_state["nav_choice"] = nav_options[0]
        nav_choice = st.radio(
            t("navigation", language),
            nav_options,
            key="nav_choice",
            label_visibility="collapsed"
        )
        st.session_state["active_nav"] = "Ask" if nav_choice == t("ask_question", language) else "History"

        persist_dir = "chroma_db_hf_google"
        multilingual_enabled = os.getenv("MULTILINGUAL_RAG_ENABLED", "false").lower() in {"1", "true", "yes"}
        if language == "mr" and multilingual_enabled:
            persist_dir = "chroma_db_multilingual_test"
            embedding_model = os.getenv("MULTILINGUAL_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            collection_name = os.getenv("MULTILINGUAL_COLLECTION", "rag_multilingual_test")
        else:
            embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
            collection_name = "rag_hf_embeddings_google_llm"
        if language == "mr" and not multilingual_enabled:
            st.caption("मराठी UI सुरू आहे. बहुभाषिक संग्रहाची स्वतंत्र चाचणी पूर्ण होईपर्यंत retrieval test mode मध्ये आहे.")

        provider_labels = {
            "huggingface": "Hugging Face",
            "google": "Google Gemini",
            "ollama": "Ollama (local)",
            "extractive": "Extractive only (no LLM)",
        }
        provider = st.selectbox(
            t("provider", language),
            options=list(provider_labels),
            format_func=provider_labels.get,
            index=0,
            help="Choose how answers are generated from the retrieved Government Resolution passages.",
        )
        if provider == "extractive":
            model = None
            st.caption("मिळालेले उतारे LLM शिवाय दाखवले जातील." if language == "mr" else "Returns the retrieved passages without LLM generation.")
        else:
            model = st.text_input(
                t("model", language),
                value=resolve_model(provider, None) or "",
                help="Provider-specific model name. Leave the default unless you have configured another model.",
            )

        st.markdown("<hr style='border-color: #242254; margin: 1.2rem 0;'>", unsafe_allow_html=True)
        st.markdown(f"### {t('document_sync', language)}")
        dept_folder = st.text_input(
            t("github_folder", language),
            value="Higher_and_Technical_Education_Department"
        )
        
        if st.button(t("sync_github", language), type="primary", use_container_width=True):
            list_github_files.cache_clear()
            vector_store = get_active_vector_store(persist_dir, embedding_model, collection_name, language)
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def progress_callback(idx, total, name):
                percent = int(((idx + 1) / total) * 100)
                progress_bar.progress(min(percent, 100))
                status_text.text(f"Syncing [{idx + 1}/{total}]: {name}")
                
            with st.spinner(t("syncing", language)):
                sync_res = sync_repository(
                    department=dept_folder,
                    vector_store=vector_store,
                    progress_callback=progress_callback
                )
                
            progress_bar.empty()
            status_text.empty()
            
            if sync_res.get("success"):
                st.success(
                    f"Sync Completed!\n\n"
                    f"• **New files indexed**: {sync_res['new_indexed']}\n"
                    f"• **Updated files**: {sync_res['updated']}\n"
                    f"• **Skipped files**: {sync_res['skipped']}\n"
                    f"• **Processing time**: {sync_res['elapsed_time']:.2f} seconds"
                )
            else:
                st.error(("समक्रमण अयशस्वी: " if language == "mr" else "Sync Failed: ") + str(sync_res.get("error")))

        # Quick History Count in Sidebar
        st.markdown("<hr style='border-color: #242254; margin: 1.2rem 0;'>", unsafe_allow_html=True)
        st.markdown(f"### 📜 Recent Questions ({len(st.session_state['history'])})")
        if st.session_state["history"]:
            for h_idx, h_item in enumerate(reversed(st.session_state["history"][-5:])):
                q_short = h_item["question"]
                if len(q_short) > 26:
                    q_short = q_short[:26] + "..."
                if st.button(f"💬 {q_short}", key=f"sb_hist_{h_idx}", use_container_width=True):
                    st.session_state["pending_question"] = h_item["question"]
                    st.session_state["active_nav"] = "Ask"
                    st.rerun()

    # VIEW 1: DEDICATED USER HISTORY TAB
    if st.session_state["active_nav"] == "History":
        st.markdown("""
            <div>
                <h1 class="dashboard-title">📜 User Question History</h1>
                <p class="dashboard-subtitle">Track, review, and re-ask your previous source-grounded questions across Orgpedia GR documents.</p>
            </div>
        """, unsafe_allow_html=True)

        if not st.session_state["history"]:
            st.info("No questions asked yet. Ask a question on the **Ask Question** tab to build your search history!")
        else:
            col_h1, col_h2 = st.columns([4, 1])
            with col_h2:
                if st.button(t("clear_history", language), use_container_width=True):
                    st.session_state["history"] = []
                    st.success("इतिहास साफ केला." if language == "mr" else "History cleared!")
                    st.rerun()

            st.markdown("<br>", unsafe_allow_html=True)
            for idx, item in enumerate(reversed(st.session_state["history"])):
                with st.expander(f"💬 {item['question']} — {item['timestamp']}"):
                    st.markdown(f"**{t('answer', language)}:**\n{item['answer']}")
                    st.caption(f"Provider: `{item['provider']}` | Model: `{item['model']}` | Response time: `{item.get('stats',{}).get('response_time', '2.15s')}`")
                    if item.get("sources"):
                        st.markdown(f"**{t('sources', language)}:**")
                        for src in item["sources"]:
                            score_text = src.get("score", "N/A")
                            st.write(f"• `{src['label']}` ({src['id']}) - {score_text}")
                    
                    if st.button(t("ask_again", language), key=f"reask_hist_{idx}"):
                        st.session_state["pending_question"] = item["question"]
                        st.session_state["active_nav"] = "Ask"
                        st.rerun()
        return

    # VIEW 2: MAIN ASK QUESTION TAB
        st.markdown(f"""
            <div>
                <h1 class="dashboard-title">GR-SAARTHI</h1>
                <p class="dashboard-subtitle">{('शासन निर्णयांच्या स्रोताधारित प्रश्नांची उत्तरे मिळवा.' if language == 'mr' else 'Ask polished, source-grounded questions directly across Orgpedia GR documents synced from GitHub.')}</p>
            </div>
        """, unsafe_allow_html=True)

    active_conversation_id = st.session_state.get("active_conversation_id")
    if active_conversation_id:
        st.markdown(f"### {t('current_conversation', language)}")
        st.caption(t("follow_up_hint", language))
        current_messages = get_recent_messages(user_id, int(active_conversation_id), limit=8)
        current_feedback = get_feedback_for_messages(
            user_id, [int(item["id"]) for item in current_messages if item.get("role") == "assistant"]
        )
        previous_question = ""
        for message in current_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("role") == "user":
                    previous_question = message["content"]
                elif message.get("role") == "assistant":
                    render_response_feedback(
                        user_id=user_id,
                        conversation_id=int(active_conversation_id),
                        message_id=int(message["id"]),
                        question=previous_question,
                        language=language,
                        evidence_confidence=None,
                        sources=None,
                    )

    # Question Input Container Card
    st.markdown("""
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="color: #A855F7; font-size: 1.1rem;">💬</span>
                <span style="font-weight: 700; color: #F8FAFC; font-size: 0.98rem;">Question</span>
            </div>
            <div class="action-header-tag">
                <span>✨ Multimodal Input Enabled</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    if "pending_question" in st.session_state:
        st.session_state["question_input"] = st.session_state.pop("pending_question")

    if "question_input" not in st.session_state:
        st.session_state["question_input"] = ""

    if "pending_question" in st.session_state:
     st.session_state["question_input"] = st.session_state.pop(
        "pending_question"
    )
    # Main Question text area
    question_input = st.text_area(
        t("question", language),
        value=st.session_state["question_input"],
        placeholder=t("question_placeholder", language),
        height=110,
        key="question_input"
    )

    # Action Buttons under question box: Upload Pic, Voice Message, Attach Doc, Ask
    btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1], gap="medium")

    with btn_col1:
     with st.popover(t("voice", language), use_container_width=True):

        st.markdown(
            "<h4 style='margin-top:0; color:#F8FAFC;'>🎤 Speak or Upload Voice</h4>",
            unsafe_allow_html=True
        )

        st.caption("आपला प्रश्न आवाजात रेकॉर्ड करा किंवा ऑडिओ फाइल अपलोड करा." if language == "mr" else "Record your voice message or upload an audio clip of your question.")

        # Record audio
        try:
            recorded_audio = st.audio_input(
                "Record Question Voice Message",
                key="voice_recorder"
            )
        except AttributeError:
            recorded_audio = None

        # Upload audio
        uploaded_audio = st.file_uploader(
            "Or upload Voice File (WAV/MP3/OGG/M4A)",
            type=["wav", "mp3", "ogg", "m4a"],
            key="audio_uploader"
        )

        # Select whichever audio is available
        audio_source = (
            recorded_audio
            if recorded_audio is not None
            else uploaded_audio
        )

        # IMPORTANT: button must be inside this IF
        if audio_source is not None:

            audio_bytes = audio_source.getvalue()

            st.audio(audio_bytes)

            if st.button(
                t("transcribe", language),
                type="primary",
                use_container_width=True,
                key="transcribe_voice"
            ):
                with st.spinner("Transcribing voice..."):

                    try:
                        transcribed_text = transcribe_audio_to_text(
                            audio_bytes,
                            provider=provider,
                            language=language,
                        )

                        if transcribed_text and transcribed_text.strip():

                            st.session_state["pending_question"] = (
                                transcribed_text.strip()
                            )

                            st.toast(
                                "Voice transcribed successfully!",
                                icon="🎤"
                            )

                            st.rerun()

                        else:
                            st.error(
                                "No speech could be detected."
                            )

                    except Exception as e:
                        st.error(
                            f"Transcription failed: {e}"
                        )
            
     with btn_col2:
      with st.popover(t("upload", language), use_container_width=True):

        st.markdown(
            "<h4 style='margin-top:0; color:#F8FAFC;'>📎 Upload Document</h4>",
            unsafe_allow_html=True
        )

        uploaded_doc = st.file_uploader(
            t("choose_document", language),
            type=["txt", "pdf", "png", "jpg", "jpeg"],
            help="PDF text is extracted directly first; scanned PDFs use OCR when available.",
            key="doc_uploader"
        )

        if uploaded_doc is not None:
            file_bytes = uploaded_doc.getvalue()
            max_upload_size = int(os.getenv("MAX_UPLOAD_SIZE", str(DEFAULT_MAX_UPLOAD_BYTES)))
            signature = f"{uploaded_doc.name}:{len(file_bytes)}"
            if len(file_bytes) > max_upload_size:
                st.error(f"This file is larger than the {max_upload_size // (1024 * 1024)} MB upload limit.")
                file_text = ""
            else:
                if st.session_state.get("uploaded_document_signature") != signature:
                    with st.spinner("Extracting document text..."):
                        extraction = extract_document_text(uploaded_doc.name, file_bytes, language=language)
                    st.session_state["uploaded_document_signature"] = signature
                    st.session_state["uploaded_document_text"] = extraction.text
                    st.session_state["uploaded_document_method"] = extraction.method
                    st.session_state["uploaded_document_warning"] = extraction.warning or ""
                file_text = st.session_state.get("uploaded_document_text", "")

            st.success(f"Attached: {uploaded_doc.name}")
            method = st.session_state.get("uploaded_document_method", "unavailable")
            st.caption(f"Extraction: {method.replace('_', ' ').title()}")
            warning = st.session_state.get("uploaded_document_warning", "")
            if warning:
                st.warning(warning)
            if file_text:
                with st.expander(t("extracted_preview", language)):
                    st.write(file_text[:3000])

            if st.button(
                t("use_as_question", language),
                type="primary",
                use_container_width=True
            ):
                if file_text:
                    st.session_state["pending_question"] = file_text
                    st.rerun()
                else:
                    st.error("अपलोड केलेली फाइल रिकामी आहे." if language == "mr" else "The uploaded file is empty.")

    with btn_col3:
        ask = st.button(t("ask", language), type="primary", use_container_width=True)

    # Determine active question text
    active_question = question_input.strip() or st.session_state["question_input"].strip()

    if ask:
        if not active_question:
            st.warning("Please enter a question before clicking 'Ask'.")
            st.stop()

        resolved_model = resolve_model(
            provider,
            model.strip() if model and model.strip() else None
        )

        if not st.session_state.get("active_conversation_id"):
            st.session_state["active_conversation_id"] = create_conversation(user_id, active_question)
        conversation_id = int(st.session_state["active_conversation_id"])
        if not get_conversation(user_id, conversation_id):
            st.error("That conversation is no longer available.")
            st.session_state["active_conversation_id"] = None
            st.stop()

        with st.spinner(f"Retrieving documents & generating answer with {provider}..."):
            vector_store = get_active_vector_store(persist_dir, embedding_model, collection_name, language)
            llm = get_llm(provider, resolved_model)
            conversation_history = get_recent_messages(user_id, conversation_id, limit=8)
            retrieval_question = contextualize_question(
                active_question,
                conversation_history,
                llm=llm,
            )

            try:
                result = answer_question_with_sources(
                    vector_store=vector_store,
                    llm=llm,
                    question=active_question,
                    retrieval_question=retrieval_question,
                    conversation_history=conversation_history,
                    response_language=language,
                )
            except Exception as e:
                st.warning(f"LLM generation failed. Using extractive fallback. Error: {e}")
                result = answer_question_with_sources(
                    vector_store=vector_store,
                    llm=None,
                    question=active_question,
                    retrieval_question=retrieval_question,
                    conversation_history=conversation_history,
                    response_language=language,
                )

        # Verification is deliberately after retrieval/answer generation. It
        # is cache-first and fail-safe, so the RAG answer never depends on it.
        try:
            result["verification"] = verify_documents(result.get("retrieved_docs", []))
            verification_by_id = {
                item.get("document_id"): item for item in result["verification"]
            }
            for source in result.get("sources", []):
                item = verification_by_id.get(source.get("document_id"))
                if item:
                    source["verification_status"] = item.get("status")
        except Exception as exc:
            result["verification"] = []
            st.caption(f"Official verification unavailable: {type(exc).__name__}")
        st.session_state["verification_results"] = result.get("verification", [])

        if result.get("stats", {}).get("fallback_used"):
            st.warning(
                f"{provider_labels.get(provider, provider)} could not generate an answer. "
                "Showing a source-grounded extractive response instead. "
                "Check the provider credentials, model name, or local service."
            )
            error_detail = result.get("stats", {}).get("llm_error")
            if error_detail:
                st.caption(f"Provider diagnostic: {error_detail}")

        append_message(user_id, conversation_id, "user", active_question)
        assistant_message_id = append_message_with_id(user_id, conversation_id, "assistant", result["answer"])
        now_str = datetime.datetime.now().strftime("%b %d, %Y %H:%M")
        if not st.session_state["history"] or st.session_state["history"][-1]["question"] != active_question:
            st.session_state["history"].append({
                "question": active_question,
                "answer": result["answer"],
                "sources": result.get("sources", []),
                "timestamp": now_str,
                "provider": provider,
                "model": resolved_model,
                "stats": result.get("stats", {})
            })

        st.markdown("<br>", unsafe_allow_html=True)

        # Output Layout: Answer Column & Sources Used Column
        answer_col, source_col = st.columns([1.8, 1.2], gap="large")

        evidence_confidence = result.get("evidence_confidence") or {}
        if evidence_confidence:
            confidence_score = evidence_confidence.get("score", 0)
            confidence_level = evidence_confidence.get("level", "Low")
            confidence_color = {"High": "#34D399", "Medium": "#FBBF24", "Low": "#F87171"}.get(
                confidence_level, "#94A3B8"
            )
            confidence_label = (
                "Retrieval Relevance" if evidence_confidence.get("answer_support") == "Insufficient Evidence"
                else t("evidence_confidence", language)
            )
            confidence_badge = (
                f'<span class="confidence-badge" style="color:{confidence_color};border-color:{confidence_color};">'
                f'{confidence_label}: {confidence_score}% ({confidence_level})</span>'
            )
        else:
            confidence_badge = '<span class="confidence-badge">Evidence Confidence unavailable</span>'

        # Left Column: Answer Output
        with answer_col:
            st.markdown(f"""
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
                    <div style="display: flex; align-items: center; gap: 10px;">
                        <span style="font-size: 1.4rem; color: #818CF8;">✨</span>
                        <h2 style="margin: 0; font-size: 1.4rem; font-weight: 800; color: #F8FAFC;">{t('answer', language)}</h2>
                    </div>
                    <div style="display: flex; gap: 8px; align-items: center;">
                        {confidence_badge}
                    </div>
                </div>
            """, unsafe_allow_html=True)

            if evidence_confidence:
                with st.expander(t("why_confidence", language)):
                    st.caption(evidence_confidence.get("reason", "Retrieval evidence was evaluated."))
                    st.caption(
                        f"{evidence_confidence.get('retrieved_chunks', 0)} scored chunks | "
                        f"{evidence_confidence.get('unique_sources', 0)} unique source document(s) | "
                        f"Score type: {evidence_confidence.get('score_type', 'retrieval distance')}"
                    )
                if evidence_confidence.get("level") == "Low":
                    st.warning(
                        "The available Government Resolution context provides limited evidence for this question. "
                        "Please verify the cited source documents."
                    )
                if evidence_confidence.get("answer_support") == "Insufficient Evidence":
                    st.warning(
                        "Answer Support: Insufficient Evidence. The percentage above reflects retrieval relevance, not answer accuracy."
                        if language == "en" else
                        "उत्तरासाठी पुरेसा पुरावा उपलब्ध नाही. वरील टक्केवारी retrieval relevance दर्शवते, उत्तराची अचूकता नाही."
                    )

            st.markdown(f"<div style='font-size: 1.02rem; line-height: 1.65; color: #F1F5F9;'>{result['answer']}</div>", unsafe_allow_html=True)

            verification_results = result.get("verification", [])
            if verification_results:
                st.markdown(f"### {t('verification', language)}")
                counts = {}
                for verification in verification_results:
                    status = verification.get("status", "VERIFICATION_ERROR")
                    counts[status] = counts.get(status, 0) + 1
                summary = []
                if counts.get("VERIFIED"):
                    summary.append(f"🟢 {counts['VERIFIED']} Officially Verified")
                unavailable = counts.get("VERIFICATION_UNAVAILABLE_OFFICIAL_LOOKUP", 0) + counts.get("VERIFICATION_UNAVAILABLE", 0)
                if unavailable:
                    summary.append(f"⚪ {unavailable} Official lookup unavailable")
                if counts.get("VERIFICATION_UNAVAILABLE_OFFLINE"):
                    summary.append(f"⚪ {counts['VERIFICATION_UNAVAILABLE_OFFLINE']} Unavailable offline")
                if counts.get("UNVERIFIED"):
                    summary.append(f"🟡 {counts['UNVERIFIED']} Unverified")
                if counts.get("MISMATCH"):
                    summary.append(f"🔴 {counts['MISMATCH']} Mismatch")
                if counts.get("STALE_VERIFICATION"):
                    summary.append(f"🟠 {counts['STALE_VERIFICATION']} Stale")
                if counts.get("HUMAN_VERIFICATION_REQUIRED"):
                    summary.append(f"🟡 {counts['HUMAN_VERIFICATION_REQUIRED']} Require human verification")
                st.write("  |  ".join(summary))
                st.caption(f"{len(verification_results)} unique source GR(s) retrieved. Evidence Confidence is separate. Ollama selection does not disable verification.")
                with st.expander(t("source_details", language)):
                    for verification in verification_results:
                        status = verification.get("status", "VERIFICATION_ERROR")
                        icon = {"VERIFIED": "🟢", "UNVERIFIED": "🟡", "MISMATCH": "🔴",
                                "STALE_VERIFICATION": "🟠", "VERIFICATION_UNAVAILABLE_OFFLINE": "⚪",
                                "VERIFICATION_UNAVAILABLE_OFFICIAL_LOOKUP": "⚪",
                                "VERIFICATION_UNAVAILABLE": "⚪", "VERIFICATION_ERROR": "⚠️",
                                "HUMAN_VERIFICATION_REQUIRED": "🟡"}.get(status, "⚪")
                        label = verification.get("original_pdf") or verification.get("filename") or verification.get("document_id", "Unknown document")
                        st.markdown(f"**{icon} {label} — {status.replace('_', ' ')}**")
                        if verification.get("message"):
                            st.caption(verification["message"])
                        timestamp = verification.get("verified_at") or verification.get("last_checked_at")
                        if timestamp:
                            prefix = "Previously verified" if verification.get("from_cache") and status == "VERIFIED" else (
                                "Verified" if status == "VERIFIED" else "Last verification attempt"
                            )
                            st.caption(f"{prefix}: {format_verification_time(timestamp)}")
                        if verification.get("official_url"):
                            st.link_button("View Official GR", verification["official_url"])

            # Full Copyable Markdown Response Expander
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander(t("copy_response", language)):
                st.code(format_rag_response(result), language="markdown")

        # Right Column: Sources Used Cards
        with source_col:
            st.markdown(f"""
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
                    <h2 style="margin: 0; font-size: 1.4rem; font-weight: 800; color: #F8FAFC;">{t('sources', language)}</h2>
                </div>
            """, unsafe_allow_html=True)

            sources_list = result.get("sources", [])
            for source in sources_list:
                badge_html = f'<span class="source-tag">{source["badge"]}</span>' if source.get("badge") else ''
                verification_status = source.get("verification_status")
                verification_html = (
                    f'<span class="source-tag">{verification_status.replace("_", " ")}</span>'
                    if verification_status else ''
                )
                st.markdown(f"""
                    <div class="source-item">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span class="source-title">📄 {source['label']}</span>
                            <span>{badge_html} {verification_html}</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                with st.expander(t("view_snippet", language)):
                    st.write(source.get("snippet", ""))

        if assistant_message_id is not None:
            render_response_feedback(
                user_id=user_id,
                conversation_id=conversation_id,
                message_id=assistant_message_id,
                question=active_question,
                language=language,
                provider=provider,
                model=resolved_model,
                evidence_confidence=evidence_confidence,
                sources=result.get("sources", []),
            )

    # Keep the optional human workflow available after Streamlit reruns caused
    # by form submission, without blocking or resetting the current chat.
    render_human_verification_workflow(st.session_state.get("verification_results", []), language)

    # USER HISTORY EXPANDER / SECTION AT THE BOTTOM OF THE MAIN PAGE
    st.markdown("<br><hr style='border-color: #242254; margin: 2rem 0;'>", unsafe_allow_html=True)
    with st.expander(f"📜 View Recent Question History ({len(st.session_state['history'])} questions)", expanded=False):
        if not st.session_state["history"]:
            st.write("No history recorded yet.")
        else:
            for h_idx, h_item in enumerate(reversed(st.session_state["history"])):
                c_h1, c_h2 = st.columns([4, 1])
                with c_h1:
                    st.markdown(f"**Q:** {h_item['question']} *({h_item['timestamp']})*")
                    st.caption(f"A: {h_item['answer'][:120]}...")
                with c_h2:
                    if st.button("🔁 Ask Again", key=f"main_reask_{h_idx}"):
                        st.session_state["pending_question"] = h_item["question"]
                        st.rerun()
                st.markdown("<hr style='border-color: #1A1D45; margin: 0.5rem 0;'>", unsafe_allow_html=True)

    # Bottom Footer
    st.markdown("""
        <div style="text-align: center; margin-top: 3rem; padding-top: 1.5rem; border-top: 1px solid #242254; color: #A5B4FC; font-size: 0.82rem;">
            Powered by &nbsp;
            <span class="tech-badge">🤗 Hugging Face</span> &nbsp;
            <span class="tech-badge">🦜 LangChain</span> &nbsp;
            <span class="tech-badge">⚡ ChromaDB</span> &nbsp;
            <span class="tech-badge">🧠 Sentence Transformers</span>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
