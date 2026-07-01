import os
from typing import Iterator

from dotenv import load_dotenv

load_dotenv()
PROVIDER = os.getenv("PROVIDER", "ollama").lower()

if PROVIDER == "ollama":
    from ollama import Client

    OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    GEN_MODEL = os.getenv("GEN_MODEL_OLLAMA", "llama3.1:8b")

    _client = Client(host=OLLAMA_BASE)

    def generate(prompt: str, temperature: float = 0.2) -> str:
        r = _client.generate(
            model=GEN_MODEL,
            prompt=prompt,
            options={"temperature": temperature},
        )
        return r["response"].strip()

    def generate_stream(prompt: str, temperature: float = 0.2) -> Iterator[str]:
        stream = _client.generate(
            model=GEN_MODEL,
            prompt=prompt,
            options={"temperature": temperature},
            stream=True,
        )
        for chunk in stream:
            text = chunk.get("response", "")
            if text:
                yield text

elif PROVIDER == "gemini":
    import google.generativeai as genai

    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    GEN_MODEL = os.getenv("GEN_MODEL_GEMINI", "gemini-2.5-flash")
    _model = genai.GenerativeModel(GEN_MODEL)

    def generate(prompt: str, temperature: float = 0.2) -> str:
        r = _model.generate_content(prompt, generation_config={"temperature": temperature})
        return (getattr(r, "text", "") or "").strip()

    def generate_stream(prompt: str, temperature: float = 0.2) -> Iterator[str]:
        stream = _model.generate_content(prompt, generation_config={"temperature": temperature}, stream=True)
        for chunk in stream:
            text = getattr(chunk, "text", "") or ""
            if text:
                yield text

else:
    raise RuntimeError(f"Unknown PROVIDER={PROVIDER}. Use 'ollama' or 'gemini'.")
