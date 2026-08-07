"""Shared TXT/PDF/image extraction with conservative local OCR fallback."""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from typing import Optional

from pypdf import PdfReader


DEFAULT_TEXT_THRESHOLD = 80
DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MARATHI_CHARS = re.compile(r"[\u0900-\u097F]")


@dataclass
class ExtractionResult:
    text: str
    pages: list[tuple[int, str]]
    method: str
    warning: Optional[str] = None


def normalize_extracted_text(text: str) -> str:
    """Remove control noise while preserving document wording and line order."""
    text = text.replace("\x00", "")
    text = re.sub(r"[\t\r ]+", " ", text)
    text = re.sub(r"\n[ ]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _useful(text: str, threshold: int) -> bool:
    return len(re.sub(r"\s+", "", text)) >= threshold


def detect_document_language(filename: str = "", text: str = "") -> str:
    """Detect English/Marathi locally, preferring extracted Unicode text."""
    devanagari = len(MARATHI_CHARS.findall(text or ""))
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    if devanagari and devanagari >= max(3, latin * 0.05):
        return "mr"
    lowered = filename.lower()
    if ".mr." in lowered or lowered.endswith(".mr.txt"):
        return "mr"
    return "en"


def ocr_languages_for(language: str | None = None) -> str:
    """Return a locally supported OCR language preference without hiding errors."""
    requested = (language or "").lower().strip()
    if requested == "mr":
        return os.getenv("OCR_LANGUAGES_MR", os.getenv("OCR_LANGUAGES", "mar+eng"))
    return os.getenv("OCR_LANGUAGES_EN", os.getenv("OCR_LANGUAGES", "eng"))


def _ocr_engine(language: str | None = None):
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None, None, "OCR dependencies are not installed."

    tesseract_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        return None, None, "Tesseract OCR is not installed or is not on PATH."
    if language == "mr":
        requested = [part for part in ocr_languages_for(language).split("+") if part]
        try:
            available = set(pytesseract.get_languages(config=""))
            missing = [part for part in requested if part not in available]
        except Exception:
            missing = requested
        if missing:
            return None, None, "Marathi OCR requires Tesseract and language data: " + ", ".join(missing)
    return pytesseract, Image, None


def extract_image_text(data: bytes, language: str | None = None) -> ExtractionResult:
    pytesseract, image_cls, error = _ocr_engine(language)
    if error:
        return ExtractionResult("", [], "unavailable", error)
    try:
        image = image_cls.open(io.BytesIO(data))
        text = normalize_extracted_text(pytesseract.image_to_string(image, lang=ocr_languages_for(language)))
        return ExtractionResult(text, [(0, text)] if text else [], "ocr")
    except Exception as exc:
        return ExtractionResult("", [], "unavailable", f"Image OCR failed: {type(exc).__name__}.")


def extract_pdf_text(data: bytes, ocr_enabled: bool = True, language: str | None = None) -> ExtractionResult:
    threshold = int(os.getenv("OCR_TEXT_THRESHOLD", str(DEFAULT_TEXT_THRESHOLD)))
    try:
        reader = PdfReader(io.BytesIO(data))
        if not reader.pages:
            return ExtractionResult("", [], "unavailable", "This PDF contains no pages.")
        direct_pages = []
        for page_number, page in enumerate(reader.pages):
            text = normalize_extracted_text(page.extract_text() or "")
            direct_pages.append((page_number, text))
    except Exception as exc:
        return ExtractionResult("", [], "unavailable", f"PDF could not be opened: {type(exc).__name__}.")

    if not ocr_enabled or all(_useful(text, threshold) for _, text in direct_pages):
        text = "\n\n".join(page_text for _, page_text in direct_pages if page_text)
        return ExtractionResult(text, direct_pages, "direct_pdf" if text else "unavailable", None if text else "PDF text extraction returned no useful text.")

    pytesseract, image_cls, ocr_error = _ocr_engine(language)
    if ocr_error:
        text = "\n\n".join(page_text for _, page_text in direct_pages if page_text)
        return ExtractionResult(text, direct_pages, "direct_pdf" if text else "unavailable", ocr_error)

    try:
        import fitz
    except ImportError:
        text = "\n\n".join(page_text for _, page_text in direct_pages if page_text)
        return ExtractionResult(text, direct_pages, "direct_pdf" if text else "unavailable", "PDF OCR rendering requires PyMuPDF.")

    ocr_language = ocr_languages_for(language)
    try:
        pdf = fitz.open(stream=data, filetype="pdf")
        pages = []
        used_ocr = False
        for page_number, direct_text in direct_pages:
            if _useful(direct_text, threshold):
                pages.append((page_number, direct_text))
                continue
            pixmap = pdf.load_page(page_number).get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            image = image_cls.open(io.BytesIO(pixmap.tobytes("png")))
            ocr_text = normalize_extracted_text(pytesseract.image_to_string(image, lang=ocr_language))
            pages.append((page_number, ocr_text))
            used_ocr = True
        text = "\n\n".join(page_text for _, page_text in pages if page_text)
        return ExtractionResult(text, pages, "ocr" if used_ocr else "direct_pdf", None if text else "OCR returned no useful text.")
    except Exception as exc:
        text = "\n\n".join(page_text for _, page_text in direct_pages if page_text)
        return ExtractionResult(text, direct_pages, "direct_pdf" if text else "unavailable", f"PDF OCR failed: {type(exc).__name__}.")


def extract_document_text(filename: str, data: bytes, ocr_enabled: bool = True, language: str | None = None) -> ExtractionResult:
    """Extract supported document bytes without persisting user-uploaded content."""
    suffix = filename.lower().split("?")[0]
    if not data:
        return ExtractionResult("", [], "unavailable", "The document is empty.")
    if suffix.endswith(".pdf"):
        if not data.startswith(b"%PDF"):
            return ExtractionResult("", [], "unavailable", "The uploaded file is not a readable PDF.")
        return extract_pdf_text(data, ocr_enabled=ocr_enabled, language=language or detect_document_language(filename))
    if suffix.endswith((".png", ".jpg", ".jpeg")):
        return extract_image_text(data, language=language or detect_document_language(filename))
    if suffix.endswith((".txt", ".text")):
        text = normalize_extracted_text(data.decode("utf-8", errors="replace"))
        return ExtractionResult(text, [(0, text)] if text else [], "direct_text" if text else "unavailable", None if text else "The text document is empty.")
    return ExtractionResult("", [], "unavailable", "Unsupported document type.")
