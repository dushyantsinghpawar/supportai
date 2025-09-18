# app/ingest.py
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Iterable, Sequence, Optional

from .pdf_utils import extract_text_from_pdf

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
SAMPLE_DIR = DATA_ROOT / "sample_docs"
UPLOADS_DIR = DATA_ROOT / "uploads"

VALID_EXTS = {".txt", ".md", ".pdf"}


def _normalize_text(text: str) -> str:
    """Light cleanup for chunking."""
    if not text:
        return ""
    # unify whitespace a bit, keep paragraph breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00A0", " ")  # nbsp -> space
    # collapse 3+ blank lines -> 2
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def _read_txt(p: Path) -> str:
    return _normalize_text(p.read_text(encoding="utf-8", errors="ignore"))


def _read_pdf(p: Path, max_pages: Optional[int] = None) -> str:
    """
    Use the common PDF extractor that works on bytes.
    Note: no OCR for scanned PDFs (images) — they’ll produce empty text.
    """
    raw = p.read_bytes()
    text = extract_text_from_pdf(raw, max_pages)
    return _normalize_text(text)


def load_texts(
    paths: Optional[Sequence[Path]] = None,
    *,
    max_pdf_pages: int = 0,  # 0 => all pages
) -> List[Tuple[str, str]]:
    """
    Load .txt/.md/.pdf from one or more folders.
    Returns: list[(doc_id, full_text)], where doc_id is the path relative to data/.
    Default sources: data/sample_docs and data/uploads.
    """
    if paths is None:
        paths = [SAMPLE_DIR, UPLOADS_DIR]

    docs: List[Tuple[str, str]] = []
    for base in paths:
        if not base.exists():
            continue
        for p in sorted(base.glob("*")):
            if not p.is_file() or p.suffix.lower() not in VALID_EXTS:
                continue

            if p.suffix.lower() in (".txt", ".md"):
                text = _read_txt(p)
            elif p.suffix.lower() == ".pdf":
                mp = None if max_pdf_pages <= 0 else int(max_pdf_pages)
                text = _read_pdf(p, mp)
            else:
                continue

            if text.strip():
                # doc_id relative to data/ so namespaces show up (e.g., uploads/foo.pdf)
                try:
                    rel = p.relative_to(DATA_ROOT)
                except ValueError:
                    rel = p.name  # fallback
                doc_id = str(rel).replace("\\", "/")
                docs.append((doc_id, text))
    return docs


def chunk_text(
    text: str,
    chunk_size: int = 900,  # words
    overlap: int = 150,     # words
) -> Iterable[str]:
    """
    Simple word-boundary chunker for both .txt and .pdf text.
    chunk_size/overlap are in WORDS (not characters).
    """
    words = text.split()
    if not words:
        return []
    out: List[str] = []
    step = max(1, chunk_size - overlap)
    i = 0
    while i < len(words):
        out.append(" ".join(words[i : i + chunk_size]))
        i += step
    return out