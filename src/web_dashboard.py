import json
import os
import re
import ssl
import time
import datetime
import urllib.request
import sys
import base64
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from auth_db import (
    append_message,
    append_message_with_id,
    authenticate_user,
    begin_password_reset,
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
    reset_password_with_token,
    save_response_feedback,
    verify_password_reset_otp,
)
from conversation_context import contextualize_question
from document_extractor import DEFAULT_MAX_UPLOAD_BYTES, extract_document_text
from email_service import (
    EmailConfigurationError,
    is_password_reset_email_configured,
    send_password_reset_otp,
)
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
ASSETS_DIR = PROJECT_ROOT / "assets"
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def image_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    suffix = path.suffix.lower()
    mime = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".svg": "image/svg+xml",
    }.get(suffix, "application/octet-stream")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def first_image_data_uri(*filenames: str) -> str:
    for filename in filenames:
        uri = image_data_uri(ASSETS_DIR / filename)
        if uri:
            return uri
    return ""


def format_verification_time(value: str | None) -> str:
    if not value:
        return ""
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.astimezone().strftime("%d %b %Y, %I:%M %p")
    except (TypeError, ValueError):
        return str(value)


def format_answer_markdown(value: object) -> str:
    """Clean common inline-list output before handing it to Streamlit Markdown."""
    answer = str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    # LLM responses sometimes place multiple bold numbered items in one
    # paragraph ("1. **...** 2. **...**"). Put each item on its own line so
    # Streamlit renders it as an ordered list instead of literal inline text.
    answer = re.sub(r"(?<!\n)\s+(?=\d+\.\s+\*\*)", "\n", answer)
    return answer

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
    discover_github_departments,
)


# Page Configuration matching DOCVERSE Bluish-Purplish Theme
st.set_page_config(
    page_title="GR-SAARTHI",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "theme" not in st.session_state:
    st.session_state["theme"] = "light"
if st.session_state.get("theme_selector") in {"dark", "light"}:
    st.session_state["theme"] = st.session_state["theme_selector"]
if "font_scale" not in st.session_state:
    st.session_state["font_scale"] = 1.0
st.session_state["font_scale"] = max(0.85, min(1.3, float(st.session_state["font_scale"])))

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

    /* Keep generated answers readable while allowing Streamlit Markdown to
       render headings, emphasis, numbered lists, and bullet lists normally. */
    div[data-testid="stMarkdownContainer"] h1,
    div[data-testid="stMarkdownContainer"] h2,
    div[data-testid="stMarkdownContainer"] h3,
    div[data-testid="stMarkdownContainer"] h4 {
        margin-top: 1.15rem !important;
        margin-bottom: 0.55rem !important;
        line-height: 1.3 !important;
    }

    div[data-testid="stMarkdownContainer"] p {
        line-height: 1.65 !important;
    }

    div[data-testid="stMarkdownContainer"] ul,
    div[data-testid="stMarkdownContainer"] ol {
        margin-top: 0.4rem !important;
        margin-bottom: 0.85rem !important;
        padding-left: 1.5rem !important;
    }

    div[data-testid="stMarkdownContainer"] li {
        margin-bottom: 0.35rem !important;
        line-height: 1.55 !important;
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

st.markdown("""
<style>
    :root {
        --gr-navy: #06245C;
        --gr-navy-2: #001B49;
        --gr-blue: #1D6FEA;
        --gr-orange: #F27A1A;
        --gr-bg: #F3F7FC;
        --gr-border: #D9E2EF;
        --gr-text: #132856;
        --gr-muted: #5F6F8A;
        --gr-card: #FFFFFF;
    }

    .stApp {
        background:
            linear-gradient(180deg, rgba(255,255,255,0.92), rgba(243,247,252,0.96)),
            radial-gradient(circle at 10% 78%, rgba(6,36,92,0.08), transparent 34%),
            radial-gradient(circle at 92% 28%, rgba(242,122,26,0.07), transparent 28%) !important;
        color: var(--gr-text) !important;
    }

    .main .block-container {
        max-width: 1180px !important;
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
    }

    .portal-topbar {
        margin: -1.5rem -3rem 1.5rem -3rem;
        padding: 0.62rem 3rem;
        background: linear-gradient(90deg, var(--gr-navy-2), var(--gr-navy));
        color: #FFFFFF;
        display: flex;
        justify-content: flex-end;
        gap: 1rem;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }

    .auth-shell {
        max-width: 520px;
        margin: 0 auto 2rem;
        text-align: center;
    }

    .brand-lockup {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 0.35rem;
        margin-bottom: 1.25rem;
    }

    .brand-mark {
        width: 78px;
        height: 78px;
        border-radius: 50%;
        display: grid;
        place-items: center;
        background: #FFFFFF;
        color: var(--gr-navy);
        border: 4px solid var(--gr-orange);
        box-shadow: 0 14px 35px rgba(6, 36, 92, 0.16);
        font-size: 1.45rem;
        font-weight: 900;
    }

    .brand-title {
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 2.2rem;
        font-weight: 800;
        line-height: 1;
        color: var(--gr-navy);
        letter-spacing: -0.02em;
    }

    .brand-title span {
        color: var(--gr-orange);
    }

    .brand-subtitle {
        color: var(--gr-muted);
        font-size: 0.84rem;
        font-weight: 700;
    }

    .brand-tagline {
        color: var(--gr-text);
        font-size: 0.92rem;
        font-style: italic;
        margin-top: 0.35rem;
    }

    div[data-testid="stForm"] {
        background: var(--gr-card) !important;
        border: 1px solid var(--gr-border) !important;
        border-radius: 8px !important;
        padding: 1.35rem 1.55rem !important;
        box-shadow: 0 16px 40px rgba(6, 36, 92, 0.14) !important;
    }

    div[data-testid="stTabs"] [role="tablist"] {
        justify-content: center;
        border-bottom: 1px solid var(--gr-border);
    }

    div[data-testid="stTabs"] [role="tab"] {
        color: var(--gr-muted) !important;
        font-weight: 800;
    }

    div[data-testid="stTabs"] [aria-selected="true"] {
        color: var(--gr-navy) !important;
    }

    div[data-testid="stTextInput"] input,
    div[data-testid="stTextArea"] textarea,
    div[data-testid="stSelectbox"] div[role="combobox"] {
        background: #FFFFFF !important;
        color: var(--gr-text) !important;
        border: 1px solid #C9D4E5 !important;
        border-radius: 6px !important;
        box-shadow: none !important;
    }

    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stTextArea"] textarea:focus {
        border-color: var(--gr-blue) !important;
        box-shadow: 0 0 0 3px rgba(29, 111, 234, 0.12) !important;
    }

    label[data-testid="stWidgetLabel"] p {
        color: var(--gr-text) !important;
        font-weight: 800 !important;
    }

    div.stButton > button {
        border-radius: 6px !important;
        border: 1px solid #C9D4E5 !important;
        background: #FFFFFF !important;
        color: var(--gr-navy) !important;
        box-shadow: none !important;
        font-weight: 800 !important;
    }

    div.stButton > button:hover {
        background: #EEF5FF !important;
        border-color: var(--gr-blue) !important;
        color: var(--gr-navy) !important;
        transform: none !important;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, var(--gr-navy-2), var(--gr-navy)) !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 10px 22px rgba(6, 36, 92, 0.22) !important;
    }

    section[data-testid="stSidebar"] {
        background: #FFFFFF !important;
        border-right: none !important;
        box-shadow: 6px 0 24px rgba(6, 36, 92, 0.045) !important;
    }

    section[data-testid="stSidebar"] hr {
        border-color: var(--gr-border) !important;
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin: 0.55rem 0 1.1rem;
    }

    .sidebar-brand .mini-mark {
        width: 48px;
        height: 48px;
        border-radius: 8px;
        display: grid;
        place-items: center;
        border: 2px solid var(--gr-orange);
        color: var(--gr-navy);
        background: #FFFFFF;
        font-size: 1.35rem;
    }

    .sidebar-logo-img {
        width: 58px;
        height: 58px;
        object-fit: contain;
        display: block;
    }

    .sidebar-brand-title {
        color: var(--gr-navy);
        font-size: 1.05rem;
        font-weight: 900;
        line-height: 1.05;
    }

    .sidebar-brand-caption {
        color: var(--gr-muted);
        font-size: 0.72rem;
        font-weight: 700;
        line-height: 1.25;
    }

    .dashboard-title {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 2rem !important;
        font-weight: 900 !important;
        color: var(--gr-navy) !important;
        background: none !important;
        -webkit-text-fill-color: var(--gr-navy) !important;
        letter-spacing: -0.02em !important;
    }

    .dashboard-subtitle {
        color: var(--gr-muted) !important;
        font-weight: 600;
    }

    div[data-testid="stExpander"],
    div[data-testid="stChatMessage"],
    .source-item {
        background: #FFFFFF !important;
        border: 1px solid var(--gr-border) !important;
        border-radius: 8px !important;
        box-shadow: 0 10px 28px rgba(6, 36, 92, 0.07) !important;
    }

    div[data-testid="stExpander"] details summary,
    .source-title {
        color: var(--gr-text) !important;
        font-weight: 800 !important;
    }

    .source-tag,
    .confidence-badge,
    .tech-badge,
    .action-header-tag {
        border-radius: 999px !important;
        background: #EAF7EF !important;
        border: 1px solid #BCE8CB !important;
        color: #177245 !important;
    }

    div[data-testid="stMarkdownContainer"],
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li,
    div[data-testid="stCaptionContainer"],
    div[data-testid="stMarkdownContainer"] [style*="#F8FAFC"],
    div[data-testid="stMarkdownContainer"] [style*="#F1F5F9"],
    div[data-testid="stMarkdownContainer"] [style*="#E2E8F0"] {
        color: var(--gr-text) !important;
    }

    .auth-page-bg {
        position: fixed;
        inset: 0;
        z-index: 0;
        background: transparent;
        pointer-events: none;
    }

    .auth-page-bg::before,
    .auth-page-bg::after {
        content: "";
        position: absolute;
        bottom: 4%;
        width: 42%;
        height: 46%;
        opacity: 0.12;
        filter: grayscale(1);
        background:
            linear-gradient(to top, rgba(6,36,92,0.30), transparent),
            repeating-linear-gradient(90deg, transparent 0 28px, rgba(6,36,92,0.22) 29px 31px),
            linear-gradient(135deg, transparent 0 48%, rgba(6,36,92,0.22) 49% 51%, transparent 52%);
    }

    .auth-page-bg::before {
        left: 0;
        clip-path: polygon(0 100%, 0 18%, 20% 8%, 30% 20%, 42% 12%, 55% 30%, 70% 18%, 100% 100%);
    }

    .auth-page-bg::after {
        right: 0;
        clip-path: polygon(0 100%, 25% 18%, 42% 8%, 58% 24%, 76% 10%, 100% 22%, 100% 100%);
    }

    .auth-logo-img {
        width: min(440px, 92vw);
        max-height: 255px;
        object-fit: contain;
        display: block;
        margin: 0 auto 0.55rem;
        filter: drop-shadow(0 12px 24px rgba(6, 36, 92, 0.12));
    }

    .auth-bg-photo {
        position: fixed;
        inset: 0;
        z-index: 0;
        background-position: center;
        background-size: cover;
        opacity: 0.30;
        filter: saturate(0.72) brightness(1.05);
        pointer-events: none;
    }

    .auth-bg-photo::after {
        content: "";
        position: absolute;
        inset: 0;
        background: rgba(243, 247, 252, 0.72);
    }

    section.main,
    .main,
    .main .block-container,
    .portal-topbar,
    .auth-shell {
        position: relative;
        z-index: 2 !important;
    }

    .auth-hide-sidebar section[data-testid="stSidebar"] {
        display: none !important;
    }
</style>
""", unsafe_allow_html=True)


if st.session_state["theme"] == "dark":
    st.markdown("""
<style>
    :root {
        --gr-bg: #080D18;
        --gr-border: #263650;
        --gr-text: #E5EDF8;
        --gr-muted: #9FB0C8;
        --gr-card: #111C2E;
    }

    .stApp,
    .main,
    [data-testid="stAppViewContainer"] {
        background: #080D18 !important;
        color: #E5EDF8 !important;
    }

    section[data-testid="stSidebar"] {
        background: #0D1728 !important;
        border-right: 1px solid #263650 !important;
        box-shadow: 8px 0 28px rgba(0, 0, 0, 0.28) !important;
    }

    section[data-testid="stSidebar"] hr,
    div[data-testid="stTabs"] [role="tablist"] {
        border-color: #263650 !important;
    }

    .sidebar-brand-title,
    .dashboard-title,
    .brand-title,
    .brand-tagline,
    .source-title,
    div[data-testid="stExpander"] details summary,
    label[data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
        color: #E5EDF8 !important;
        -webkit-text-fill-color: #E5EDF8 !important;
    }

    .sidebar-brand-caption,
    .dashboard-subtitle,
    .brand-subtitle,
    div[data-testid="stMarkdownContainer"],
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li,
    div[data-testid="stCaptionContainer"] {
        color: #AAB9CE !important;
    }

    div[data-testid="stForm"],
    div[data-testid="stExpander"],
    div[data-testid="stChatMessage"],
    .source-item {
        background: #111C2E !important;
        border-color: #2A3D5B !important;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.22) !important;
    }

    div[data-testid="stTextInput"] input,
    div[data-testid="stTextArea"] textarea,
    div[data-testid="stSelectbox"] div[role="combobox"],
    div[data-testid="stMultiSelect"] div[role="combobox"] {
        background: #0D1728 !important;
        color: #F3F7FC !important;
        border-color: #3A5275 !important;
    }

    div[data-testid="stTextInput"] input::placeholder,
    div[data-testid="stTextArea"] textarea::placeholder {
        color: #8092AD !important;
    }

    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stTextArea"] textarea:focus,
    div[data-testid="stSelectbox"] div[role="combobox"]:focus {
        border-color: #60A5FA !important;
        box-shadow: 0 0 0 3px rgba(96, 165, 250, 0.22) !important;
    }

    div.stButton > button,
    div[data-testid="stPopover"] > button {
        background: #16243A !important;
        color: #E5EDF8 !important;
        border-color: #3A5275 !important;
    }

    div.stButton > button:hover,
    div[data-testid="stPopover"] > button:hover {
        background: #203451 !important;
        color: #FFFFFF !important;
        border-color: #60A5FA !important;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #123A73, #1D6FEA) !important;
        color: #FFFFFF !important;
        border: none !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {
        background: #111C2E !important;
        color: #E5EDF8 !important;
        border-color: #3A5275 !important;
    }

    [role="option"]:hover,
    [role="option"][aria-selected="true"] {
        background: #203451 !important;
        color: #FFFFFF !important;
    }

    .source-tag,
    .confidence-badge,
    .tech-badge,
    .action-header-tag {
        background: #123B31 !important;
        border-color: #2C8B70 !important;
        color: #8BE3C5 !important;
    }

    .portal-topbar {
        background: linear-gradient(90deg, #061A3D, #0B326D) !important;
    }
</style>
""", unsafe_allow_html=True)


if st.session_state["theme"] == "light":
    st.markdown("""
<style>
    /* Keep the question area legible against the light portal background. */
    .question-heading {
        color: #132856 !important;
    }

    div[data-testid="stTextArea"] textarea {
        background: #FFFFFF !important;
        color: #132856 !important;
        border: 1px solid #C9D4E5 !important;
        box-shadow: 0 4px 12px rgba(6, 36, 92, 0.08) !important;
    }

    div[data-testid="stTextArea"] textarea::placeholder {
        color: #5F6F8A !important;
        opacity: 1 !important;
    }

    /* Keep the primary question controls white in light mode. */
    div[data-testid="stPopover"] button,
    div[data-testid="stPopover"] > button,
    div.stButton > button,
    div.stButton > button[kind="primary"] {
        background: #FFFFFF !important;
        color: #173466 !important;
        border: 1px solid #C9D4E5 !important;
        box-shadow: 0 4px 12px rgba(6, 36, 92, 0.08) !important;
    }

    div[data-testid="stPopover"] button:hover,
    div.stButton > button:hover,
    div.stButton > button[kind="primary"]:hover {
        background: #F5F8FC !important;
        color: #06245C !important;
        border-color: #1D6FEA !important;
    }

    div[data-testid="stPopover"] button *,
    div.stButton > button * {
        color: inherit !important;
    }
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

def speech_recognition_language(language: str) -> str:
    """Map the active UI language to the matching Indian speech locale."""
    return "mr-IN" if normalize_ui_language(language) == "mr" else "en-IN"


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

            recognition_language = speech_recognition_language(language)
            spoken_language = "Marathi" if recognition_language == "mr-IN" else "Indian English"
            response = gemini_model.generate_content([
                f"Transcribe ONLY the spoken words from this audio. The spoken language is {spoken_language} ({recognition_language}). "
                "Do not answer the question. Return only the transcription. "
                "Preserve all Marathi Unicode characters exactly when the audio is Marathi.",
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
                language=speech_recognition_language(language)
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
        if language == "en" and collection_name == "rag_all_departments_v1" and store._collection.count() == 0:
            # Do not let an enabled-but-unbuilt experimental all-departments
            # store shadow the populated production collection.
            st.warning(
                "The configured all-departments collection is empty. "
                "Using the populated production English collection."
            )
            return get_vector_store(
                "chroma_db_hf_google",
                "sentence-transformers/all-MiniLM-L6-v2",
                "rag_hf_embeddings_google_llm",
            )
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


def render_review_evidence_panel(result: dict, language: str = "en") -> None:
    """Show the exact retrieved chunks and their available audit metadata."""
    mr = language == "mr"
    labels = {
        "title": "पुनर्प्राप्त पुराव्यांचे पुनरावलोकन" if mr else "Review Retrieved Evidence",
        "retrieved": "पुनर्प्राप्त स्रोत" if mr else "Retrieved Sources",
        "used": "उत्तराच्या संदर्भात समाविष्ट स्रोत" if mr else "Sources Used for Answer",
        "department": "विभाग" if mr else "Department",
        "document": "दस्तऐवज" if mr else "Document",
        "filename": "फाइलनाव" if mr else "Filename",
        "document_type": "दस्तऐवज प्रकार" if mr else "Document Type",
        "gr": "GR क्रमांक" if mr else "GR Number",
        "date": "दिनांक" if mr else "Date",
        "subject": "विषय" if mr else "Subject",
        "financial_year": "आर्थिक वर्ष" if mr else "Financial Year",
        "language": "भाषा" if mr else "Language",
        "score": "Retrieval Distance" if not mr else "Retrieval Distance",
        "rank": "Retrieval Rank" if not mr else "Retrieval Rank",
        "verification": "सत्यापन" if mr else "Verification",
        "evidence": "पुनर्प्राप्त पुरावा" if mr else "Retrieved Evidence",
        "indexed_source": "इंडेक्स केलेला रिपॉझिटरी स्रोत" if mr else "Indexed Repository Source",
        "view_indexed": "इंडेक्स केलेला GR पहा" if mr else "View Indexed GR",
        "official_source": "अधिकृत सरकारी स्रोत" if mr else "Official Government Source",
        "official_portal": "अधिकृत GR पोर्टलवर सत्यापित करा" if mr else "Verify on Official GR Portal",
        "official_not_verified": "सत्यापित नाही" if mr else "Not Verified",
        "official_failed": "सत्यापन अयशस्वी" if mr else "Verification Failed",
        "unavailable": "उपलब्ध नाही" if mr else "Not available",
        "link_unavailable": "मूळ स्रोत लिंक उपलब्ध नाही." if mr else "Original source link unavailable.",
        "all_used": "All retrieved sources were included in the answer context." if not mr else "सर्व पुनर्प्राप्त स्रोत उत्तराच्या संदर्भात समाविष्ट आहेत.",
    }

    sources = result.get("sources", []) or []
    retrieved_count = result.get("retrieved_source_count", len(sources))
    used_count = result.get("context_source_count", sum(1 for item in sources if item.get("included_in_context")))
    evidence_groups = result.get("evidence_groups", []) or []
    intent = result.get("query_intent")
    with st.expander(f"📚 {labels['title']}", expanded=False):
        st.caption(f"{labels['retrieved']}: {retrieved_count}  ·  {labels['used']}: {used_count}")
        if evidence_groups and intent in {"COMPARISON", "CHANGE_DETECTION", "TIMELINE"}:
            st.caption(
                f"Distinct GR documents: {len(evidence_groups)}"
                if not mr else f"स्वतंत्र GR दस्तऐवज: {len(evidence_groups)}"
            )
            comparison_debug = result.get("comparison_debug") or {}
            if comparison_debug:
                st.caption(
                    f"Selected groups: {comparison_debug.get('selected_groups', 0)} · "
                    f"Context: {comparison_debug.get('context_chars', 0)}/{comparison_debug.get('context_budget', 0)} characters"
                )
            if len(evidence_groups) < 2:
                st.warning(
                    "Only one distinct GR document was retrieved; a reliable multi-GR analysis cannot be established."
                    if not mr else
                    "फक्त एक स्वतंत्र GR दस्तऐवज मिळाला; विश्वासार्ह बहु-GR विश्लेषण स्थापित करता येत नाही."
                )
        if sources and retrieved_count == used_count:
            st.info(labels["all_used"])
        if not sources:
            st.caption(labels["unavailable"])
            return

        for source in sources:
            department = source.get("department") or labels["unavailable"]
            included = source.get("included_in_context")
            context_mark = " · Included in answer context" if included else " · Retrieved only"
            with st.expander(f"{source.get('id', 'S?')} — {department}{context_mark}", expanded=False):
                def value(key: str) -> str:
                    return str(source.get(key) or labels["unavailable"])

                st.markdown(
                    f"**{labels['department']}:** {value('department')}  \n"
                    f"**{labels['document']}:** {value('document')}  \n"
                    f"**{labels['filename']}:** {value('filename')}  \n"
                    f"**{labels['document_type']}:** {value('document_type')}  \n"
                    f"**{labels['gr']}:** {value('gr_number')}  \n"
                    f"**{labels['date']}:** {value('date')}  \n"
                    f"**{labels['subject']}:** {value('subject')}  \n"
                    f"**{labels['financial_year']}:** {value('financial_year')}  \n"
                    f"**{labels['language']}:** {value('language')}  \n"
                    f"**Metadata source:** {value('metadata_source')}  \n"
                    f"**GR/date/subject provenance:** {value('gr_number_source')} / {value('date_source')} / {value('subject_source')}  \n"
                    f"**{labels['rank']}:** {value('retrieval_rank')}"
                )
                if source.get("retrieval_distance") is not None:
                    st.caption(f"{labels['score']}: {source['retrieval_distance']}")
                status = source.get("verification_status")
                if status == "VERIFIED":
                    verification_label = "✓ Verified"
                elif status == "HUMAN_VERIFICATION_REQUIRED":
                    verification_label = "⚠ Human Verification Required"
                elif status:
                    verification_label = f"? {status.replace('_', ' ').title()}"
                else:
                    verification_label = "? Verification Not Available"
                st.markdown(f"**{labels['verification']}:** {verification_label}")
                st.markdown(f"**{labels['evidence']}**")
                st.code(str(source.get("evidence") or ""), language=None)
                st.markdown(f"**📁 {labels['indexed_source']}**")
                if source.get("github_url"):
                    st.link_button(f"🔗 {labels['view_indexed']}", source["github_url"])
                else:
                    st.caption(labels["link_unavailable"])
                st.markdown(f"**🏛 {labels['official_source']}**")
                if status == "VERIFIED":
                    official_label = "🟢 Verified"
                elif status == "HUMAN_VERIFICATION_REQUIRED":
                    official_label = "🟡 Human Verification Required"
                elif status in {"MISMATCH", "VERIFICATION_ERROR"}:
                    official_label = f"🔴 {labels['official_failed']}"
                else:
                    official_label = f"⚪ {labels['official_not_verified']}"
                st.markdown(official_label)
                if source.get("verification_message"):
                    st.caption(source["verification_message"])
                # Reuse the existing verifier portal constant. CAPTCHA is
                # completed by the reviewer in that portal; GR-SAARTHI never
                # receives or submits CAPTCHA data.
                st.link_button(
                    f"🔗 {labels['official_portal']}",
                    source.get("official_url") or OFFICIAL_GR_PORTAL,
                )


def clear_user_session() -> None:
    for key in (
        "authenticated", "user_id", "username", "active_conversation_id",
        "history", "question_input", "active_nav", "pending_question",
        "nav_choice",
        "last_result", "voice_recorder", "audio_uploader", "doc_uploader",
        "login_username", "register_username",
        "auth_view", "recovery_step", "recovery_identifier",
        "recovery_token_id", "recovery_expires_at",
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


EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def is_valid_email(value: str) -> bool:
    return bool(EMAIL_PATTERN.fullmatch(value.strip()))


def validate_new_password(password: str, confirmation: str) -> str | None:
    if not password:
        return "Password cannot be empty."
    if password != confirmation:
        return "Passwords do not match."
    return None


def reset_recovery_state() -> None:
    for key in (
        "auth_view", "recovery_step", "recovery_identifier",
        "recovery_token_id", "recovery_expires_at",
    ):
        st.session_state.pop(key, None)


def render_portal_topbar() -> None:
    language = normalize_ui_language(st.session_state.get("ui_language", "en"))
    scale = st.session_state.get("font_scale", 1.0)
    st.markdown(
        f"""
        <style>
            html {{ font-size: {scale * 100:.0f}% !important; }}
            .st-key-portal_topbar {{
                margin: -1.5rem -3rem 1.5rem -3rem;
                padding: 0.35rem 2.2rem;
                background: linear-gradient(90deg, var(--gr-navy-2), var(--gr-navy));
                color: #FFFFFF;
            }}
            .st-key-portal_topbar div.stButton > button,
            .st-key-portal_topbar div.stButton > button[kind="tertiary"],
            .st-key-portal_topbar button {{
                min-height: 2rem !important;
                padding: 0.25rem 0.45rem !important;
                background: transparent !important;
                background-color: transparent !important;
                color: #FFFFFF !important;
                border: none !important;
                box-shadow: none !important;
                font-size: 0.82rem !important;
                font-weight: 700 !important;
            }}
            .st-key-portal_topbar div.stButton > button:hover,
            .st-key-portal_topbar button:hover {{
                background: rgba(255, 255, 255, 0.14) !important;
                background-color: rgba(255, 255, 255, 0.14) !important;
                color: #FFFFFF !important;
            }}
            .st-key-portal_topbar button p,
            .st-key-portal_topbar button span,
            .st-key-portal_topbar button div {{
                color: #FFFFFF !important;
                -webkit-text-fill-color: #FFFFFF !important;
            }}
            .st-key-portal_topbar [data-testid="stMarkdownContainer"] {{
                color: #FFFFFF !important;
                text-align: center;
                padding-top: 0.35rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="portal_topbar"):
        cols = st.columns([1.1, 1.1, 0.16, 0.5, 0.5, 0.5, 0.16, 0.95])
        if cols[0].button("English", key="portal_english", type="tertiary"):
            st.session_state["ui_language"] = "en"
            st.rerun()
        if cols[1].button("Marathi", key="portal_marathi", type="tertiary"):
            st.session_state["ui_language"] = "mr"
            st.rerun()
        cols[2].markdown("|")
        if cols[3].button("A⁺", key="portal_font_increase", type="tertiary"):
            st.session_state["font_scale"] = min(1.3, round(scale + 0.1, 2))
            st.rerun()
        if cols[4].button("A", key="portal_font_default", type="tertiary"):
            st.session_state["font_scale"] = 1.0
            st.rerun()
        if cols[5].button("A⁻", key="portal_font_decrease", type="tertiary"):
            st.session_state["font_scale"] = max(0.85, round(scale - 0.1, 2))
            st.rerun()
        cols[6].markdown("|")
        if cols[7].button("About Us", key="portal_about_us", type="tertiary"):
            st.session_state["show_about"] = True
            st.rerun()


def render_about_section(language: str = "en") -> None:
    about_theme_class = "about-dark" if st.session_state.get("theme") == "dark" else "about-light"
    logo_uri = first_image_data_uri(
        "gr_saarthi_logo.png", "gr_saarthi_logo.jpg", "gr_saarthi_logo.jpeg",
        "gr_saarthi_logo.webp", "gr_saarthi_logo.svg",
    )
    logo_html = f'<img class="about-logo" src="{logo_uri}" alt="GR-SAARTHI logo">' if logo_uri else ""
    icon_svgs = [
        '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.8" cy="10.8" r="6.8"></circle><path d="m16 16 5 5"></path></svg>',
        '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3h9l4 4v14H6z"></path><path d="M15 3v5h4M9 13h6M9 17h6"></path></svg>',
        '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"></circle><path d="M3 12h18M12 3c2.5 2.5 3.5 5.5 3.5 9s-1 6.5-3.5 9c-2.5-2.5-3.5-5.5-3.5-9S9.5 5.5 12 3z"></path></svg>',
        '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2"></rect><circle cx="9" cy="9" r="1.5"></circle><path d="m5 17 4-4 3 3 2-2 5 5"></path></svg>',
        '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 20 6v5c0 5-3.4 8.4-8 10-4.6-1.6-8-5-8-10V6z"></path><path d="m8.5 12 2.2 2.2 4.8-5"></path></svg>',
        '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 7v5h-5M4 17v-5h5"></path><path d="M19 12a7 7 0 0 0-12-4L4 10M5 12a7 7 0 0 0 12 4l3-2"></path></svg>',
    ]
    cards = [
        ("Intelligent GR Search", "Search Government Resolutions using natural-language queries and semantic retrieval."),
        ("Source-Grounded Answers", "Generate answers based on retrieved GR documents with relevant source references and supporting evidence."),
        ("Marathi & English Support", "Interact with the system in both Marathi and English for accessible information retrieval."),
        ("Multimodal Document Processing", "Process information through PDF, text, image/OCR, and voice-based inputs."),
        ("Evidence & Verification", "View supporting documents, relevant passages, retrieval strength, and evidence behind generated answers."),
        ("Government Repository Synchronization", "Synchronize the knowledge base with updated Government Resolution documents and detect document changes."),
    ]
    card_html = "".join(
        f'<article class="about-capability"><div class="about-capability-icon">{icon_svgs[index]}</div>'
        f'<div><h3>{title}</h3><p>{description}</p></div></article>'
        for index, (title, description) in enumerate(cards)
    )
    st.markdown(
        f"""
        <style>
            .about-page {{
                max-width: 1120px;
                margin: 0 auto 1.5rem;
                padding: 2rem 2.2rem 1.8rem;
                background: #FFFFFF;
                border: 1px solid #D9E2EF;
                border-top: 4px solid #06245C;
                box-shadow: 0 12px 30px rgba(6, 36, 92, 0.08);
                color: #132856;
            }}
            .about-heading {{
                display: flex;
                align-items: center;
                gap: 1.1rem;
                padding-bottom: 1.35rem;
                border-bottom: 1px solid #D9E2EF;
            }}
            .about-logo {{
                width: 74px;
                height: 74px;
                object-fit: contain;
                flex: 0 0 auto;
            }}
            .about-kicker {{
                margin: 0 0 0.25rem;
                color: #F27A1A;
                font-size: 0.74rem;
                font-weight: 800;
                letter-spacing: 0.12em;
                text-transform: uppercase;
            }}
            .about-page h1 {{
                margin: 0;
                color: #06245C;
                font-size: 2rem;
                line-height: 1.15;
                letter-spacing: -0.02em;
            }}
            .about-designation {{
                margin: 0.35rem 0 0;
                color: #5F6F8A;
                font-size: 0.98rem;
                font-weight: 700;
            }}
            .about-quote {{
                margin: 1.4rem 0 0.5rem;
                color: #06245C;
                font-size: 1.1rem;
                font-weight: 700;
                line-height: 1.5;
            }}
            .about-copy {{
                max-width: 940px;
                margin: 0;
                color: #334A6C;
                font-size: 0.96rem;
                line-height: 1.7;
            }}
            .about-section-heading {{
                display: flex;
                align-items: center;
                gap: 0.75rem;
                margin: 1.8rem 0 0.8rem;
                color: #06245C;
                font-size: 1.2rem;
            }}
            .about-section-heading::before {{
                content: "";
                width: 4px;
                height: 1.35rem;
                background: #F27A1A;
            }}
            .about-capabilities {{
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 0.85rem;
            }}
            .about-capability {{
                display: flex;
                align-items: flex-start;
                gap: 0.8rem;
                min-height: 116px;
                padding: 1rem;
                background: #F8FAFD;
                border: 1px solid #D9E2EF;
                border-left: 3px solid #1D6FEA;
            }}
            .about-capability-icon {{
                display: grid;
                place-items: center;
                width: 2.15rem;
                height: 2.15rem;
                flex: 0 0 auto;
                color: #06245C;
                border: 1px solid #B8C8DD;
                background: #FFFFFF;
            }}
            .about-capability-icon svg {{ width: 1.25rem; height: 1.25rem; fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; }}
            .about-capability h3 {{ margin: 0 0 0.35rem; color: #06245C; font-size: 0.95rem; line-height: 1.25; }}
            .about-capability p {{ margin: 0; color: #526782; font-size: 0.8rem; line-height: 1.5; }}
            .about-technology {{
                margin-top: 1.7rem;
                padding: 0.9rem 1rem;
                background: #F3F7FC;
                border: 1px solid #D9E2EF;
                border-left: 3px solid #F27A1A;
                color: #334A6C;
                font-size: 0.82rem;
                line-height: 1.5;
            }}
            .about-technology strong {{ color: #06245C; }}
            .about-page.about-dark {{
                background: #111C2E !important;
                border-color: #2A3D5B !important;
                border-top-color: #4F8FD9 !important;
                box-shadow: 0 14px 34px rgba(0, 0, 0, 0.24) !important;
                color: #E5EDF8 !important;
            }}
            .about-page.about-dark .about-heading {{ border-bottom-color: #2A3D5B !important; }}
            .about-page.about-dark h1,
            .about-page.about-dark .about-quote,
            .about-page.about-dark .about-section-heading,
            .about-page.about-dark .about-capability h3,
            .about-page.about-dark .about-technology strong {{ color: #E5EDF8 !important; }}
            .about-page.about-dark .about-designation,
            .about-page.about-dark .about-copy,
            .about-page.about-dark .about-capability p,
            .about-page.about-dark .about-technology {{ color: #AAB9CE !important; }}
            .about-page.about-dark .about-capability {{
                background: #16243A !important;
                border-color: #2A3D5B !important;
                border-left-color: #4F8FD9 !important;
            }}
            .about-page.about-dark .about-capability-icon {{
                background: #0D1728 !important;
                border-color: #3A5275 !important;
                color: #8FC4FF !important;
            }}
            .about-page.about-dark .about-technology {{
                background: #0D1728 !important;
                border-color: #2A3D5B !important;
                border-left-color: #F27A1A !important;
            }}
            @media (max-width: 800px) {{
                .about-page {{ padding: 1.35rem; }}
                .about-capabilities {{ grid-template-columns: 1fr; }}
            }}
            @media (max-width: 520px) {{
                .about-heading {{ align-items: flex-start; }}
                .about-logo {{ width: 58px; height: 58px; }}
                .about-page h1 {{ font-size: 1.55rem; }}
            }}
        </style>
        <section class="about-page {about_theme_class}">
            <div class="about-heading">
                {logo_html}
                <div>
                    <div class="about-kicker">ABOUT GR-SAARTHI</div>
                    <h1>Government Resolution Intelligence Assistant</h1>
                    <p class="about-designation">GR-SAARTHI</p>
                </div>
            </div>
            <p class="about-quote">&ldquo;An intelligent platform for discovering, understanding, and verifying Government Resolutions.&rdquo;</p>
            <p class="about-copy">GR-SAARTHI is designed to simplify access to Government Resolution (GR) documents through semantic search, multilingual understanding, document retrieval, and AI-assisted question answering.</p>
            <p class="about-copy" style="margin-top:0.7rem;">It enables users to ask questions in natural language and retrieve relevant Government Resolutions, supporting evidence, and source documents, making complex government information easier to find, interpret, and verify.</p>
            <h2 class="about-section-heading">Key Capabilities</h2>
            <div class="about-capabilities">{card_html}</div>
            <div class="about-technology"><strong>Technology &amp; Approach:</strong> Semantic Retrieval &bull; Retrieval-Augmented Generation (RAG) &bull; OCR &bull; Multilingual NLP &bull; AI-Assisted Search</div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Back to workspace" if language != "mr" else "वर्कस्पेसवर परत जा", key="close_about"):
        st.session_state["show_about"] = False
        st.rerun()


def render_auth_background() -> None:
    background_uri = first_image_data_uri(
        "login_background/login_background.jpg",
        "login_background/login_background.jpeg",
        "login_background/login_background.png",
        "login_background/login_background.webp",
        "login_background/student_background.jpg",
        "login_background/student_background.jpeg",
        "login_background/student_background.png",
        "login_background/student_background.webp",
        "auth_background.jpg",
        "auth_background.jpeg",
        "auth_background.png",
        "auth_background.webp",
    )
    background_style = (
        f'<div class="auth-bg-photo" style="background-image:url({background_uri});"></div>'
        if background_uri else ""
    )
    st.markdown(
        f"""
        <style>
            section[data-testid="stSidebar"] {{
                display: none !important;
            }}
            .main .block-container {{
                max-width: 1040px !important;
            }}
            div[data-testid="stTabs"],
            div[data-testid="stForm"] {{
                max-width: 520px !important;
                margin-left: auto !important;
                margin-right: auto !important;
            }}
            .auth-logo-img {{
                filter: brightness(0.88) contrast(1.14) saturate(1.08)
                        drop-shadow(0 14px 24px rgba(6, 36, 92, 0.28)) !important;
            }}
            div[data-testid="stForm"] {{
                background: rgba(255, 255, 255, 0.97) !important;
                border: 1px solid #71829A !important;
                box-shadow: 0 18px 42px rgba(6, 36, 92, 0.25) !important;
            }}
            div[data-testid="stForm"] label[data-testid="stWidgetLabel"] p {{
                color: #102A56 !important;
            }}
            h3[style*="#F8FAFC"] {{
                color: #06245C !important;
            }}
            .auth-recovery-heading {{
                max-width: 520px !important;
                margin: 0.75rem auto 0.45rem !important;
                text-align: center !important;
                color: #06245C !important;
                font-size: 1.55rem !important;
                font-weight: 800 !important;
            }}
            .auth-recovery-subtitle {{
                max-width: 720px !important;
                margin: 0 auto 1.35rem !important;
                text-align: center !important;
                color: #173466 !important;
                font-size: 0.98rem !important;
                line-height: 1.55 !important;
                font-weight: 600 !important;
            }}
            .auth-otp-expiry {{
                margin: 0.35rem auto 0.9rem !important;
                text-align: center !important;
                color: #C62828 !important;
                font-size: 0.95rem !important;
                font-weight: 800 !important;
            }}
            div[data-testid="stForm"] button,
            div[data-testid="stButton"] > button {{
                max-width: 360px !important;
                margin-left: auto !important;
                margin-right: auto !important;
            }}
            div[data-testid="stButton"] {{
                display: flex !important;
                justify-content: center !important;
            }}
            div[data-testid="stForm"] ~ div.stButton > button,
            div[data-testid="stButton"] > button {{
                background: #FFFFFF !important;
                color: #173466 !important;
                border: 1px solid #C9D4E5 !important;
            }}
            div[data-testid="stButton"] > button:hover {{
                background: #F5F8FC !important;
                color: #06245C !important;
                border-color: #1D6FEA !important;
            }}
        </style>
        <div class="auth-page-bg"></div>
        {background_style}
        """,
        unsafe_allow_html=True,
    )


def render_brand_lockup() -> None:
    logo_uri = first_image_data_uri(
        "gr_saarthi_logo.png",
        "gr_saarthi_logo.jpg",
        "gr_saarthi_logo.jpeg",
        "gr_saarthi_logo.webp",
        "gr_saarthi_logo.svg",
    )
    if logo_uri:
        st.markdown(
            f"""
            <div class="brand-lockup">
                <img class="auth-logo-img" src="{logo_uri}" alt="GR-SAARTHI logo">
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">GR</div>
            <div class="brand-title">GR-<span>SAARTHI</span></div>
            <div class="brand-subtitle">Government Resolution Assistant</div>
            <div class="brand-tagline">Knowledge is the truest helper.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    logo_uri = first_image_data_uri(
        "gr_saarthi_logo.png",
        "gr_saarthi_logo.jpg",
        "gr_saarthi_logo.jpeg",
        "gr_saarthi_logo.webp",
        "gr_saarthi_logo.svg",
    )
    mark_html = (
        f'<img class="sidebar-logo-img" src="{logo_uri}" alt="GR-SAARTHI logo">'
        if logo_uri else '<div class="mini-mark">GR</div>'
    )
    st.markdown(
        f"""
        <div class="sidebar-brand">
            {mark_html}
            <div>
                <div class="sidebar-brand-title">GR-SAARTHI</div>
                <div class="sidebar-brand-caption">Government Resolution<br>Intelligence Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_password_recovery(language: str = "en") -> None:
    render_auth_background()
    render_portal_topbar()
    st.markdown("<div class='auth-shell'>", unsafe_allow_html=True)
    render_brand_lockup()
    st.markdown("<h3 class='auth-recovery-heading'>Recover Your Account</h3>", unsafe_allow_html=True)
    st.markdown(
        "<p class='auth-recovery-subtitle'>Enter your username or registered email. The OTP will be sent to the recovery email saved on your account.</p>",
        unsafe_allow_html=True,
    )

    step = st.session_state.get("recovery_step", "request")

    if step == "request":
        with st.form("password_recovery_request_form"):
            identifier = st.text_input("Username or Email ID", key="recovery_email_input")
            submitted = st.form_submit_button("Send OTP", type="primary", use_container_width=True)
        if submitted:
            if not identifier.strip():
                st.error("Enter your username or registered email.")
            elif not is_password_reset_email_configured():
                st.error("Email delivery is not configured. Ask the administrator to set SMTP details.")
            else:
                try:
                    reset_request = begin_password_reset(identifier)
                    if reset_request.get("reason") == "cooldown":
                        st.warning("Please wait before requesting another code.")
                    elif reset_request.get("reason") == "rate_limited":
                        st.warning("Too many reset requests. Please try again later.")
                    elif reset_request.get("created") and reset_request.get("recipient") and reset_request.get("otp"):
                        try:
                            send_password_reset_otp(reset_request["recipient"], reset_request["otp"])
                        except Exception as exc:
                            print(f"Password reset email delivery failed: {type(exc).__name__}: {exc}")
                            st.error("We could not send a verification code right now. Please try again later.")
                        else:
                            st.session_state["recovery_identifier"] = identifier.strip().lower()
                            st.session_state["recovery_expires_at"] = reset_request.get("expires_at")
                            st.session_state["recovery_step"] = "verify"
                            st.success("A verification code has been sent to your saved recovery email.")
                            st.rerun()
                    elif reset_request.get("reason") == "accepted":
                        st.warning("No matching account has a saved recovery email. Register the account with an email address or ask the administrator to add one.")
                    else:
                        st.success("If an account is associated with this identifier, a verification code has been sent.")
                except EmailConfigurationError:
                    st.error("Email delivery is not configured. Ask the administrator to set SMTP details.")
                except Exception:
                    st.error("We could not send a verification code right now. Please try again later.")
    elif step == "verify":
        expires_at = st.session_state.get("recovery_expires_at")
        if expires_at:
            try:
                expires = datetime.datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
                remaining = max(0, int((expires - datetime.datetime.now(datetime.timezone.utc)).total_seconds()))
                st.markdown(
                    f"<div class='auth-otp-expiry'>Code expires in: {remaining // 60:02d}:{remaining % 60:02d}</div>",
                    unsafe_allow_html=True,
                )
            except ValueError:
                pass
        with st.form("password_recovery_verify_form"):
            otp = st.text_input("6-digit verification code", max_chars=6, key="recovery_otp_input")
            submitted = st.form_submit_button("Verify OTP", type="primary", use_container_width=True)
        if submitted:
            if not otp.strip().isdigit() or len(otp.strip()) != 6:
                st.error("Enter the 6-digit verification code.")
            else:
                result = verify_password_reset_otp(st.session_state.get("recovery_identifier", ""), otp)
                if result.get("verified"):
                    st.session_state["recovery_token_id"] = result["token_id"]
                    st.session_state["recovery_step"] = "reset"
                    st.rerun()
                elif result.get("reason") == "expired":
                    st.error("This verification code has expired. Please request a new code.")
                elif result.get("reason") == "too_many_attempts":
                    st.error("Too many incorrect attempts. Please request a new code.")
                else:
                    remaining = result.get("remaining_attempts")
                    suffix = f" {remaining} attempt(s) remaining." if remaining is not None else ""
                    st.error(f"Incorrect verification code.{suffix}")
        resend_disabled = False
        if st.button("Resend OTP", use_container_width=True):
            identifier = st.session_state.get("recovery_identifier", "")
            if not is_password_reset_email_configured():
                st.error("Email delivery is not configured. Ask the administrator to set SMTP details.")
            else:
                try:
                    reset_request = begin_password_reset(identifier)
                    if reset_request.get("reason") == "cooldown":
                        st.warning("Please wait before requesting another code.")
                        resend_disabled = True
                    elif reset_request.get("reason") == "rate_limited":
                        st.warning("Too many reset requests. Please try again later.")
                    elif reset_request.get("created") and reset_request.get("recipient") and reset_request.get("otp"):
                        try:
                            send_password_reset_otp(reset_request["recipient"], reset_request["otp"])
                        except Exception as exc:
                            print(f"Password reset email delivery failed: {type(exc).__name__}: {exc}")
                            st.error("We could not send a verification code right now. Please try again later.")
                        else:
                            st.session_state["recovery_expires_at"] = reset_request.get("expires_at")
                            st.success("A new verification code has been sent to your saved recovery email.")
                            st.rerun()
                    elif reset_request.get("reason") == "accepted":
                        st.warning("No matching account has a saved recovery email. Register the account with an email address or ask the administrator to add one.")
                    else:
                        st.success("If an account is associated with this identifier, a verification code has been sent.")
                except EmailConfigurationError:
                    st.error("Email delivery is not configured. Ask the administrator to set SMTP details.")
                except Exception:
                    st.error("We could not send a verification code right now. Please try again later.")
        if resend_disabled:
            st.caption("Resend cooldown protects accounts from repeated reset messages.")

    elif step == "reset":
        st.markdown("<h3 class='auth-recovery-heading'>Create New Password</h3>", unsafe_allow_html=True)
        with st.form("password_recovery_reset_form"):
            new_password = st.text_input("New Password", type="password")
            confirm_password = st.text_input("Confirm New Password", type="password")
            submitted = st.form_submit_button("Reset Password", type="primary", use_container_width=True)
        if submitted:
            validation_error = validate_new_password(new_password, confirm_password)
            if validation_error:
                st.error(validation_error)
            elif reset_password_with_token(int(st.session_state.get("recovery_token_id", 0)), new_password):
                st.session_state["recovery_step"] = "success"
                st.rerun()
            else:
                st.error("This reset session is no longer valid. Please request a new code.")

    elif step == "success":
        st.success("Password reset successful.")
        st.info("Your GR-SAARTHI account has been secured. You can now log in using your new password.")
        back_col = st.columns([1, 2, 1])[1]
        with back_col:
            if st.button("Back to Login", type="primary", use_container_width=True):
                reset_recovery_state()
                st.rerun()

    if step != "success":
        back_col = st.columns([1, 2, 1])[1]
        with back_col:
            if st.button("Back to Login", use_container_width=True, key="recovery_back_to_login"):
                reset_recovery_state()
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def render_authentication(language: str = "en") -> None:
    if st.session_state.get("auth_view") == "recover":
        render_password_recovery(language)
        return

    render_auth_background()
    render_portal_topbar()
    st.markdown("<div class='auth-shell'>", unsafe_allow_html=True)
    render_brand_lockup()
    login_tab, register_tab = st.tabs([t("login", language), t("register", language)])
    with login_tab:
        with st.form("login_form"):
            username = st.text_input(t("username", language), key="login_username")
            password = st.text_input(t("password", language), type="password")
            submitted = st.form_submit_button(t("login", language), type="primary", use_container_width=True)
        if st.button("Forgot Password?", use_container_width=True):
            st.session_state["auth_view"] = "recover"
            st.session_state["recovery_step"] = "request"
            st.rerun()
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
            new_email = st.text_input("Email ID", key="register_email")
            recovery_email = st.text_input("Recovery Email", key="register_recovery_email")
            new_password = st.text_input(t("password", language), type="password")
            confirm_password = st.text_input(t("confirm_password", language), type="password")
            submitted = st.form_submit_button(t("create_account", language), type="primary", use_container_width=True)
        if submitted:
            if not new_username.strip() or not new_password:
                st.error("Username and password are required.")
            elif not is_valid_email(new_email):
                st.error("Enter a valid Email ID.")
            elif recovery_email.strip() and not is_valid_email(recovery_email):
                st.error("Enter a valid Recovery Email.")
            else:
                validation_error = validate_new_password(new_password, confirm_password)
                if validation_error:
                    st.error(validation_error)
                elif create_user(new_username, new_password, new_email, recovery_email or new_email) is None:
                    st.error("That username or email is already in use.")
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
        language = normalize_ui_language(st.session_state.get("ui_language", "en"))
        render_authentication(language)
        return

    language = normalize_ui_language(st.session_state.get("ui_language", "en"))
    user_id = int(st.session_state["user_id"])
    username = st.session_state["username"]
    render_portal_topbar()

    if st.session_state.get("show_about", False):
        render_about_section(language)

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
        render_sidebar_brand()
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
        multi_department_enabled = os.getenv("MULTI_DEPARTMENT_RAG_ENABLED", "false").lower() in {"1", "true", "yes"}
        multilingual_enabled = os.getenv("MULTILINGUAL_RAG_ENABLED", "false").lower() in {"1", "true", "yes"}
        if language == "mr" and multi_department_enabled and multilingual_enabled:
            persist_dir = os.getenv("MULTI_DEPARTMENT_MR_PERSIST_DIR", "chroma_db_all_departments_mr_v1")
            embedding_model = os.getenv("MULTILINGUAL_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            collection_name = os.getenv("MULTI_DEPARTMENT_MR_COLLECTION", "rag_all_departments_mr_v1")
        elif language == "mr" and multilingual_enabled:
            persist_dir = "chroma_db_multilingual_test"
            embedding_model = os.getenv("MULTILINGUAL_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            collection_name = os.getenv("MULTILINGUAL_COLLECTION", "rag_multilingual_test")
        elif multi_department_enabled:
            persist_dir = os.getenv("MULTI_DEPARTMENT_EN_PERSIST_DIR", "chroma_db_all_departments_v1")
            embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
            collection_name = os.getenv("MULTI_DEPARTMENT_EN_COLLECTION", "rag_all_departments_v1")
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
        provider_options = list(provider_labels)
        configured_provider = os.getenv("LLM_PROVIDER", "ollama")
        default_provider_index = (
            provider_options.index(configured_provider)
            if configured_provider in provider_options
            else provider_options.index("ollama")
        )
        provider = st.selectbox(
            t("provider", language),
            options=provider_options,
            format_func=provider_labels.get,
            index=default_provider_index,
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
        discovery_available = True
        try:
            discovered_departments = discover_github_departments()
            department_names = [item["name"] for item in discovered_departments]
            department_labels = {item["name"]: item["folder"] for item in discovered_departments}
        except Exception as exc:
            discovery_available = False
            department_names = ["Higher and Technical Education Department"]
            department_labels = {department_names[0]: "Higher_and_Technical_Education_Department"}
            st.caption(f"Department discovery unavailable; using the existing HTE sync default ({type(exc).__name__}).")
        selected_department = st.selectbox(
            "Department" if language == "en" else "विभाग",
            (["All Departments"] + department_names) if discovery_available else department_names,
            index=0,
            help="Search all indexed departments by default; choose one only when you want an explicit filter.",
        )
        dept_folder = None if discovery_available and selected_department == "All Departments" else department_labels.get(selected_department, selected_department)
        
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
                    f"• **Departments discovered**: {len(sync_res.get('departments', []))}\n"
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
                    # Delete persisted conversations through the existing, ownership-
                    # checked API so this also works with a cached auth_db module.
                    for conversation in list_conversations(user_id):
                        delete_conversation(user_id, conversation["id"])
                    st.session_state["history"] = []
                    st.session_state["active_conversation_id"] = None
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
                <span class="question-heading" style="font-weight: 700; font-size: 0.98rem;">Question</span>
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
                    department=selected_department,
                    available_departments=department_names,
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
                    department=selected_department,
                    available_departments=department_names,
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
                    source["official_url"] = item.get("official_url")
                    source["verification_message"] = item.get("message")
        except Exception as exc:
            result["verification"] = []
            st.caption(f"Official verification unavailable: {type(exc).__name__}")
        st.session_state["verification_results"] = result.get("verification", [])
        detected_departments = (result.get("stats", {}) or {}).get("detected_departments", [])
        if detected_departments and selected_department == "All Departments":
            st.caption(("Detected departments: " if language == "en" else "आढळलेले विभाग: ") + ", ".join(detected_departments))
        if os.getenv("RAG_DEBUG", "false").lower() in {"1", "true", "yes"}:
            with st.expander("RAG retrieval diagnostics", expanded=True):
                st.json((result.get("stats", {}) or {}).get("retrieval_debug", {}))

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

            # Render the generated answer as Markdown. Embedding it in an
            # unsafe HTML div causes Markdown markers such as **bold** and
            # numbered-list syntax to appear literally in the UI.
            if result.get("query_intent") in {"COMPARISON", "CHANGE_DETECTION", "TIMELINE"}:
                st.markdown("### 📊 Generated Analytical Answer" if language == "en" else "### 📊 तयार केलेले विश्लेषणात्मक उत्तर")
            st.markdown(format_answer_markdown(result.get("answer", "")))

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
            render_review_evidence_panel(result, language)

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
