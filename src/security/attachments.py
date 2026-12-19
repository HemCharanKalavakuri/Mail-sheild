from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO


MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_FILES = 5
MAX_TEXT_CHARS = 40_000


@dataclass
class AttachmentText:
    filename: str
    kind: str
    text: str
    error: str | None = None


def extract_attachment_text(filename: str, content_type: str, data: bytes) -> AttachmentText:
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1][:180]
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if len(data) > MAX_FILE_BYTES:
        return AttachmentText(name, ext, "", "File exceeds the 10 MB limit.")
    if ext == "pdf" or content_type == "application/pdf":
        try:
            try:
                from pypdf import PdfReader

                reader = PdfReader(BytesIO(data), strict=False)
                text = "\n".join(page.extract_text() or "" for page in reader.pages[:30])
            except ImportError:
                import fitz

                with fitz.open(stream=data, filetype="pdf") as document:
                    text = "\n".join(page.get_text() for page in document[:30])
            return AttachmentText(name, "pdf", text[:MAX_TEXT_CHARS], None if text.strip() else "No selectable text found; scanned PDFs need OCR.")
        except Exception as exc:
            return AttachmentText(name, "pdf", "", f"Could not read PDF: {exc}")
    if ext in {"png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp"} or content_type.startswith("image/"):
        try:
            from PIL import Image
            import pytesseract

            with Image.open(BytesIO(data)) as image:
                text = pytesseract.image_to_string(image.convert("RGB"), timeout=15)
            return AttachmentText(name, "image", text[:MAX_TEXT_CHARS], None if text.strip() else "No readable text detected in image.")
        except Exception as exc:
            return AttachmentText(name, "image", "", f"Image OCR unavailable or failed: {exc}")
    return AttachmentText(name, ext or "unknown", "", "Only PDF and common image files are supported.")
