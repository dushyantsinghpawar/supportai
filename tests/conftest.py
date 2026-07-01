"""
API-level tests (FastAPI TestClient against app.main) are intentionally out of
scope here: app/main.py builds RAGPipeline at import time, which requires a
live Ollama/Gemini provider to embed the corpus. Cleanly patching that needs
the same lazy-init pattern used in ui/app.py's standalone mode. These tests
instead cover the pure-logic retrieval/fusion/chunking functions, which don't
depend on a live provider.
"""
