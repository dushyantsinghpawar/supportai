from io import BytesIO
from typing import Optional
from pypdf import PdfReader

def extract_text_from_pdf(data: bytes, max_pages: Optional[int] = None) -> str:
    """
    Extract reasonably clean text from PDF bytes.
    max_pages: limit pages for very large PDFs (None = all pages).
    """
    reader = PdfReader(BytesIO(data))
    pages = reader.pages if max_pages is None else reader.pages[:max_pages]
    out = []
    for p in pages:
        try:
            txt = p.extract_text() or ""
        except Exception:
            txt = ""
        out.append(txt)
    return "\n".join(out).strip()