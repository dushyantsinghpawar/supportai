# app/embeddings.py
from __future__ import annotations

import os
from typing import List
import numpy as np
from dotenv import load_dotenv

load_dotenv()
PROVIDER = os.getenv("PROVIDER", "ollama").lower()

if PROVIDER == "ollama":
    from ollama import Client
    OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    EMB_MODEL = os.getenv("EMB_MODEL_OLLAMA", "nomic-embed-text")
    _client = Client(host=OLLAMA_BASE)

    def embed_texts(texts: List[str]) -> "np.ndarray":
        vecs = []
        for t in texts:
            # Ollama returns {"embedding": [...]}
            r = _client.embeddings(model=EMB_MODEL, prompt=t)
            v = np.asarray(r["embedding"], dtype="float32")
            if v.ndim != 1:
                v = v.reshape(-1)
            vecs.append(v)
        E = np.stack(vecs, axis=0).astype("float32")
        # Ensure no NaN/Inf
        np.nan_to_num(E, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return E

elif PROVIDER == "gemini":
    import google.generativeai as genai
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    EMB_MODEL = os.getenv("EMB_MODEL_GEMINI", "text-embedding-004")

    def embed_texts(texts: List[str]) -> "np.ndarray":
        vecs = []
        for t in texts:
            r = genai.embed_content(model=EMB_MODEL, content=t)
            # Google client returns {"embedding": [...]}
            v = np.asarray(r["embedding"], dtype="float32")
            if v.ndim != 1:
                v = v.reshape(-1)
            vecs.append(v)
        E = np.stack(vecs, axis=0).astype("float32")
        np.nan_to_num(E, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return E

else:
    raise RuntimeError(f"Unknown PROVIDER={PROVIDER}. Use 'ollama' or 'gemini'.")