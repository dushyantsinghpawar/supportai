import pathlib
from typing import List, Tuple


def load_texts(root: str = "data/sample_docs") -> List[Tuple[str, str]]:
    paths = sorted(pathlib.Path(root).glob("*.txt"))
    docs = []
    for p in paths:
        text = p.read_text(encoding="utf-8")
        docs.append((p.name, text))
    return docs


def chunk_text(text: str, chunk_size=600, overlap=80):
    tokens = text.split()
    out = []
    i = 0
    while i < len(tokens):
        window = tokens[i : i + chunk_size]
        out.append(" ".join(window))
        i += max(1, chunk_size - overlap)
    return out
