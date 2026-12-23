"""Turn an uploaded file into plain text, failing cleanly."""

from __future__ import annotations

import io

MAX_PDF_PAGES = 100


class UploadError(ValueError):
    """A problem with the file that is safe to show to the user."""


def parse(filename: str, data: bytes, max_bytes: int, max_chars: int) -> str:
    if not data:
        raise UploadError("The file is empty.")
    if len(data) > max_bytes:
        raise UploadError(f"The file is larger than {max_bytes // 1_000_000} MB.")
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "pdf":
        text = _pdf(data)
    elif suffix in {"txt", "md", "markdown"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise UploadError("The file is not valid UTF-8 text.") from error
        if "\x00" in text:
            raise UploadError("The file looks binary, not text.")
    else:
        raise UploadError("Only PDF, TXT and Markdown files are supported.")
    # PDFs can yield lone surrogates, which cannot be encoded or sent anywhere.
    text = text.encode("utf-8", "replace").decode("utf-8")
    if not text.strip():
        raise UploadError("No text could be read from the file.")
    if len(text) > max_chars:
        raise UploadError(f"The text is longer than {max_chars:,} characters.")
    return text


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if len(reader.pages) > MAX_PDF_PAGES:
            raise UploadError(f"The PDF has more than {MAX_PDF_PAGES} pages.")
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except UploadError:
        raise
    except Exception as error:  # pypdf raises many types on malformed input
        raise UploadError("The PDF is broken or encrypted.") from error
