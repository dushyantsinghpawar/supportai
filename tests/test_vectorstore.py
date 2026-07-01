import numpy as np

import app.vectorstore as vectorstore_mod
from app.vectorstore import VectorStore


def test_l2_normalize_unit_length_and_handles_zero_vector():
    vs = VectorStore()
    X = np.array([[3.0, 4.0], [0.0, 0.0]], dtype="float32")
    out = vs._l2_normalize(X)
    norms = np.linalg.norm(out, axis=1)
    assert np.isclose(norms[0], 1.0)
    assert np.isfinite(out).all()  # zero vector must not produce NaN/Inf


def test_build_and_search_with_fake_embeddings(monkeypatch):
    fake_vectors = {
        "doc about cats": [1.0, 0.0],
        "doc about dogs": [0.0, 1.0],
        "cats": [1.0, 0.0],
    }

    def fake_embed_texts(texts):
        return np.array([fake_vectors[t] for t in texts], dtype="float32")

    monkeypatch.setattr(vectorstore_mod, "embed_texts", fake_embed_texts)

    vs = VectorStore()
    vs.add_documents([("cat_doc", "doc about cats"), ("dog_doc", "doc about dogs")])
    vs.build()

    hits = vs.search("cats", k=1)
    assert hits[0][0] == "cat_doc"


def test_search_on_empty_store_returns_empty():
    vs = VectorStore()
    assert vs.search("anything") == []
