import os
import numpy as np
from typing import List
from dotenv import load_dotenv

load_dotenv()
PROVIDER = os.getenv("PROVIDER", "ollama").lower()

if PROVIDER == "ollama":
    # ✅ Use the Client to target a host
    from ollama import Client
    OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    EMB_MODEL = os.getenv("EMB_MODEL_OLLAMA", "nomic-embed-text")

    _client = Client(host=OLLAMA_BASE)

    def embed_texts(texts: List[str]) -> np.ndarray:
        embs = []
        for t in texts:
            r = _client.embeddings(model=EMB_MODEL, prompt=t)
            embs.append(r["embedding"])
        return np.array(embs, dtype="float32")

elif PROVIDER == "gemini":
    import google.generativeai as genai
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    EMB_MODEL = os.getenv("EMB_MODEL_GEMINI", "text-embedding-004")

    def embed_texts(texts: List[str]) -> np.ndarray:
        embs = []
        for t in texts:
            r = genai.embed_content(model=EMB_MODEL, content=t)
            embs.append(r["embedding"])
        return np.array(embs, dtype="float32")

else:
    raise RuntimeError(f"Unknown PROVIDER={PROVIDER}. Use 'ollama' or 'gemini'.")