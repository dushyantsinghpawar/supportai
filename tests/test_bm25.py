from app.retrievers.bm25 import BM25Retriever


def _build(docs):
    bm25 = BM25Retriever()
    bm25.add_documents(docs)
    bm25.build()
    return bm25


def test_bm25_ranks_exact_keyword_match_first():
    docs = [
        ("doc_a", "The VPN grants off-campus access to library databases."),
        ("doc_b", "Office hours run Monday through Thursday for advising."),
        ("doc_c", "Room change requests open two weeks into the term."),
    ]
    bm25 = _build(docs)
    results = bm25.search("VPN library access", k=3)
    assert results[0][0] == "doc_a"


def test_bm25_search_returns_doc_id_text_score_tuples():
    docs = [("doc_a", "password reset requires two factor verification")]
    bm25 = _build(docs)
    results = bm25.search("password reset", k=1)
    assert len(results) == 1
    doc_id, text, score = results[0]
    assert doc_id == "doc_a"
    assert isinstance(score, float)


def test_bm25_empty_index_returns_empty():
    bm25 = BM25Retriever()
    assert bm25.search("anything") == []
