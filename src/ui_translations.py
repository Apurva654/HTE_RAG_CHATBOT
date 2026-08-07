"""Centralized, offline UI translations for GR-SAARTHI."""

from __future__ import annotations

UI_TEXT = {
    "en": {
        "language": "Language / भाषा",
        "app_subtitle": "Government Resolution Intelligence Assistant",
        "login": "Login", "register": "Register", "username": "Username",
        "password": "Password", "confirm_password": "Confirm Password",
        "create_account": "Create account", "logout": "Logout",
        "new_chat": "+ New Chat", "my_chats": "My Chats",
        "navigation": "Navigation", "ask_question": "📌 Ask Question",
        "history_tab": "📜 User History", "question": "Question",
        "question_placeholder": "Ask your question about Government Resolutions...",
        "voice": "🎤 Voice Msg", "upload": "📎 Upload PDF / Image",
        "ask": "Ask", "provider": "LLM Provider", "model": "Model",
        "document_sync": "Document Sync", "github_folder": "GitHub Department Folder",
        "sync_github": "Sync with GitHub", "sources": "Sources Used",
        "evidence_confidence": "Evidence Confidence", "verification": "GR Verification",
        "history": "Question History", "answer": "Answer",
        "continue_verification": "Continue Verification",
        "open_official_portal": "Open Official Maharashtra GR Portal",
        "human_required": "Human Verification Required",
        "offline": "Verification Unavailable — Offline",
        "source_details": "Source verification details",
        "why_confidence": "Why this confidence?",
    },
    "mr": {
        "language": "भाषा / Language",
        "app_subtitle": "शासन निर्णय बुद्धिमत्ता सहाय्यक",
        "login": "लॉगिन", "register": "नोंदणी", "username": "वापरकर्ता नाव",
        "password": "पासवर्ड", "confirm_password": "पासवर्डची पुष्टी करा",
        "create_account": "खाते तयार करा", "logout": "लॉगआउट",
        "new_chat": "+ नवीन चॅट", "my_chats": "माझ्या चॅट्स",
        "navigation": "नेव्हिगेशन", "ask_question": "📌 प्रश्न विचारा",
        "history_tab": "📜 प्रश्न इतिहास", "question": "प्रश्न",
        "question_placeholder": "शासन निर्णयांबद्दल प्रश्न विचारा...",
        "voice": "🎤 आवाज संदेश", "upload": "📎 PDF / प्रतिमा अपलोड करा",
        "ask": "विचारा", "provider": "LLM प्रदाता", "model": "मॉडेल",
        "document_sync": "दस्तऐवज समक्रमण", "github_folder": "GitHub विभाग फोल्डर",
        "sync_github": "GitHub सह समक्रमित करा", "sources": "वापरलेले स्रोत",
        "evidence_confidence": "पुरावा विश्वास पातळी", "verification": "शासन निर्णय पडताळणी",
        "history": "प्रश्न इतिहास", "answer": "उत्तर",
        "continue_verification": "पडताळणी सुरू ठेवा",
        "open_official_portal": "अधिकृत महाराष्ट्र शासन पोर्टल उघडा",
        "human_required": "मानवी पडताळणी आवश्यक",
        "offline": "पडताळणी उपलब्ध नाही — ऑफलाइन",
        "source_details": "स्रोत पडताळणी तपशील",
        "why_confidence": "या विश्वास पातळीचे कारण",
    },
}

UI_TEXT["en"].update({
    "logged_in_as": "Logged in as", "multimodal": "✨ Multimodal Input Enabled",
    "view_snippet": "View Snippet", "recent_questions": "Recent Questions",
    "clear_history": "Clear History", "ask_again": "Ask Again",
    "current_conversation": "Current Conversation", "follow_up_hint": "Ask a follow-up below to continue this chat.",
    "voice_heading": "🎤 Speak or Upload Voice", "record_voice": "Record Question Voice Message",
    "upload_voice": "Or upload Voice File (WAV/MP3/OGG/M4A)", "transcribe": "🗣️ Transcribe Voice to Text",
    "upload_document": "📎 Upload Document", "choose_document": "Choose TXT, PDF, PNG, or JPG",
    "extracted_preview": "Extracted Text Preview", "use_as_question": "📝 Use as Question",
    "copy_response": "🔗 Copyable full response", "response_stats": "Response statistics",
    "syncing": "Syncing files from GitHub...", "extracting": "Extracting document text...",
    "view_history": "View Recent Question History",
    "official_reference": "Official Reference / Sanketank", "official_department": "Official GR Department",
    "official_date": "Official GR Date", "official_title": "Official GR Title",
    "official_url": "Official GR URL (optional; Maharashtra Government domain only)",
})
UI_TEXT["mr"].update({
    "logged_in_as": "\u0932\u0949\u0917 \u0907\u0928 \u0915\u0947\u0932\u0947\u0932\u0947 \u0935\u093e\u092a\u0930\u0915\u0930\u094d\u0924\u093e",
    "multimodal": "✨ \u092c\u0939\u0941\u092a\u0926\u094d\u0927\u0924\u0940 \u0907\u0928\u092a\u0941\u091f \u0938\u0915\u094d\u0937\u092e",
    "view_snippet": "\u0938\u0902\u092c\u0902\u0927\u093f\u0924 \u092e\u091c\u0915\u0942\u0930 \u092a\u0939\u093e", "recent_questions": "\u0905\u0932\u0940\u0915\u0921\u0940\u0932 \u092a\u094d\u0930\u0936\u094d\u0928",
    "clear_history": "\u0907\u0924\u093f\u0939\u093e\u0938 \u0938\u093e\u092b \u0915\u0930\u093e", "ask_again": "\u092a\u0941\u0928\u094d\u0939\u093e \u0935\u093f\u091a\u093e\u0930\u093e",
    "current_conversation": "\u0938\u0927\u094d\u092f\u093e\u091a\u0940 \u091a\u0945\u091f", "follow_up_hint": "\u091a\u0945\u091f \u0938\u0941\u0930\u0942 \u0920\u0947\u0935\u0923\u094d\u092f\u093e\u0938\u093e\u0920\u0940 \u0916\u093e\u0932\u0940\u0932 \u092a\u0941\u0922\u0940\u0932 \u092a\u094d\u0930\u0936\u094d\u0928 \u0935\u093f\u091a\u093e\u0930\u093e.",
    "voice_heading": "🎤 \u0906\u0935\u093e\u091c \u0930\u0947\u0915\u0949\u0930\u094d\u0921 \u0915\u0930\u093e", "record_voice": "\u092a\u094d\u0930\u0936\u094d\u0928\u093e\u091a\u093e \u0906\u0935\u093e\u091c \u0930\u0947\u0915\u0949\u0930\u094d\u0921 \u0915\u0930\u093e",
    "upload_voice": "\u0906\u0935\u093e\u091c \u092b\u093e\u0907\u0932 \u0905\u092a\u0932\u094b\u0921 \u0915\u0930\u093e", "transcribe": "🗣️ \u0906\u0935\u093e\u091c\u093e\u091a\u0947 \u0932\u093f\u092a\u094d\u092f\u0902\u0924\u0930 \u0915\u0930\u093e",
    "upload_document": "📎 \u0926\u0938\u094d\u0924\u0910\u0935\u091c \u0905\u092a\u0932\u094b\u0921 \u0915\u0930\u093e", "choose_document": "TXT, PDF, PNG \u0915\u093f\u0902\u0935\u093e JPG \u0928\u093f\u0935\u0921\u093e",
    "extracted_preview": "\u092e\u093f\u0933\u093e\u0932\u0947\u0932\u094d\u092f\u093e \u092e\u091c\u0915\u0942\u0930\u093e\u091a\u0947 \u092a\u0942\u0930\u094d\u0935\u093e\u0935\u0932\u094b\u0915\u0928", "use_as_question": "📝 \u092a\u094d\u0930\u0936\u094d\u0928 \u092e\u094d\u0939\u0923\u0942\u0928 \u0935\u093e\u092a\u0930\u093e",
    "copy_response": "🔗 \u092a\u094d\u0930\u0924\u093f\u0932\u093f\u092a\u0940\u092f \u0909\u0924\u094d\u0924\u0930", "response_stats": "\u0909\u0924\u094d\u0924\u0930 \u0906\u0915\u0921\u0947\u0935\u093e\u0930\u0940",
    "syncing": "GitHub \u092b\u093e\u0907\u0932\u0940 \u0938\u092e\u0915\u094d\u0930\u092e\u093f\u0924 \u0915\u0930\u0924 \u0906\u0939\u0947...", "extracting": "\u0926\u0938\u094d\u0924\u0910\u0935\u091c\u093e\u0924\u0940\u0932 \u092e\u091c\u0915\u0942\u0930 \u0915\u093e\u0922\u0924 \u0906\u0939\u0947...",
    "view_history": "\u0905\u0932\u0940\u0915\u0921\u0940\u0932 \u092a\u094d\u0930\u0936\u094d\u0928 \u0907\u0924\u093f\u0939\u093e\u0938 \u092a\u0939\u093e",
    "official_reference": "\u0905\u0927\u093f\u0915\u0943\u0924 \u0938\u0902\u0915\u0947\u0924\u093e\u0902\u0915", "official_department": "\u0905\u0927\u093f\u0915\u0943\u0924 \u0936\u093e\u0938\u0928 \u0928\u093f\u0930\u094d\u0923\u092f \u0935\u093f\u092d\u093e\u0917",
    "official_date": "\u0905\u0927\u093f\u0915\u0943\u0924 \u0936\u093e\u0938\u0928 \u0928\u093f\u0930\u094d\u0923\u092f \u0926\u093f\u0928\u093e\u0902\u0915", "official_title": "\u0905\u0927\u093f\u0915\u0943\u0924 \u0936\u093e\u0938\u0928 \u0928\u093f\u0930\u094d\u0923\u092f \u0936\u0940\u0930\u094d\u0937\u0915",
    "official_url": "\u0905\u0927\u093f\u0915\u0943\u0924 GR URL (\u0907\u091a\u094d\u091b\u093f\u0915; \u0915\u0947\u0935\u0933 Maharashtra Government domain)",
})

UI_TEXT["en"].update({
    "appearance": "Appearance", "light_mode": "☀️ Light Mode", "dark_mode": "🌙 Dark Mode",
    "feedback_question": "Was this answer helpful?", "feedback_helpful": "Helpful", "feedback_not_helpful": "Not Helpful",
    "feedback_reason": "What could be improved?", "feedback_comment": "Additional feedback (optional)",
    "feedback_submit": "Submit Feedback", "feedback_thanks": "Thank you for your feedback.", "feedback_saved": "✓ Feedback saved",
    "feedback_wrong_gr": "Wrong GR retrieved", "feedback_incomplete": "Answer was incomplete",
    "feedback_not_relevant": "Answer did not address my question", "feedback_incorrect": "Incorrect information",
    "feedback_bad_source": "Source was not useful", "feedback_wrong_language": "Wrong language",
    "feedback_verification_unclear": "Verification information was unclear", "feedback_other": "Other",
})
UI_TEXT["mr"].update({
    "appearance": "दृश्य स्वरूप", "light_mode": "प्रकाश मोड", "dark_mode": "गडद मोड",
    "feedback_question": "हे उत्तर उपयुक्त होते का?", "feedback_helpful": "उपयुक्त", "feedback_not_helpful": "उपयुक्त नाही",
    "feedback_reason": "काय सुधारता येईल?", "feedback_comment": "अतिरिक्त अभिप्राय (ऐच्छिक)",
    "feedback_submit": "अभिप्राय पाठवा", "feedback_thanks": "आपल्या अभिप्रायाबद्दल धन्यवाद.", "feedback_saved": "✓ अभिप्राय जतन केला",
    "feedback_wrong_gr": "चुकीचा शासन निर्णय मिळाला", "feedback_incomplete": "उत्तर अपूर्ण होते",
    "feedback_not_relevant": "उत्तर माझ्या प्रश्नाशी संबंधित नव्हते", "feedback_incorrect": "माहिती चुकीची होती",
    "feedback_bad_source": "स्रोत उपयुक्त नव्हता", "feedback_wrong_language": "उत्तर चुकीच्या भाषेत होते",
    "feedback_verification_unclear": "पडताळणीची माहिती स्पष्ट नव्हती", "feedback_other": "इतर",
})


def t(key: str, language: str = "en") -> str:
    return UI_TEXT.get(language, UI_TEXT["en"]).get(key, UI_TEXT["en"].get(key, key))


def normalize_ui_language(value: str | None) -> str:
    return "mr" if str(value or "").lower() in {"mr", "marathi", "मराठी"} else "en"
