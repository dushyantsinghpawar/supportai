from app.rag_pipeline import RAGPipeline


def test_rrf_fuse_ranks_docs_in_both_lists_highest():
    dense = [("a", "text a", 0.9), ("b", "text b", 0.8), ("c", "text c", 0.7)]
    bm25 = [("b", "text b", 5.0), ("d", "text d", 4.0)]
    fused = RAGPipeline._rrf_fuse(dense, bm25, k=10, rrf_k=60)
    assert fused[0][0] == "b"
    assert {f[0] for f in fused} == {"a", "b", "c", "d"}


def test_rrf_fuse_respects_k_limit():
    dense = [("a", "t", 1.0), ("b", "t", 0.9), ("c", "t", 0.8)]
    fused = RAGPipeline._rrf_fuse(dense, [], k=2)
    assert len(fused) == 2


def test_rrf_fuse_dense_only_preserves_rank_order():
    dense = [("a", "t", 1.0), ("b", "t", 0.5)]
    fused = RAGPipeline._rrf_fuse(dense, [], k=10)
    assert [f[0] for f in fused] == ["a", "b"]
