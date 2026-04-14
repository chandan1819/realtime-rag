"""Unit tests for retrieval utilities (MMR, RRF, metrics)."""
import pytest
from retrieval.retrieval_service import mmr_rerank, RetrievalService
from retrieval.vector_store import SearchResult
from evaluation.metrics import (
    compute_recall_at_k,
    compute_precision_at_k,
    compute_mrr,
)


def make_result(doc_id: str, chunk_idx: int = 0, score: float = 0.9) -> SearchResult:
    return SearchResult(
        doc_id=doc_id,
        chunk_index=chunk_idx,
        text=f"Text from {doc_id}",
        score=score,
        metadata={},
        source=f"src/{doc_id}",
    )


class TestMMR:
    def test_returns_top_k(self):
        results = [make_result(f"doc{i}") for i in range(10)]
        embeddings = [[float(i)] * 128 for i in range(10)]
        query_vec = [0.5] * 128
        selected = mmr_rerank(query_vec, results, embeddings, top_k=5)
        assert len(selected) == 5

    def test_does_not_exceed_results(self):
        results = [make_result("doc1"), make_result("doc2")]
        embeddings = [[1.0] * 128, [0.0] * 128]
        selected = mmr_rerank([0.5] * 128, results, embeddings, top_k=10)
        assert len(selected) <= 2

    def test_lambda_1_is_pure_relevance(self):
        results = [make_result("doc1", score=0.9), make_result("doc2", score=0.5)]
        embeddings = [[1.0] * 128, [0.0] * 128]
        selected = mmr_rerank([1.0] * 128, results, embeddings, top_k=2, lambda_mult=1.0)
        assert selected[0].doc_id == "doc1"


class TestRetrievalMetrics:
    def test_perfect_recall(self):
        retrieved = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        assert compute_recall_at_k(retrieved, relevant, k=3) == 1.0

    def test_zero_recall(self):
        assert compute_recall_at_k(["x", "y"], {"a", "b"}, k=2) == 0.0

    def test_partial_recall(self):
        assert compute_recall_at_k(["a", "x", "b"], {"a", "b", "c"}, k=3) == pytest.approx(2 / 3)

    def test_precision(self):
        assert compute_precision_at_k(["a", "x", "b"], {"a", "b"}, k=3) == pytest.approx(2 / 3)

    def test_mrr_first_result_relevant(self):
        mrr = compute_mrr([["a", "b", "c"]], [{"a"}])
        assert mrr == pytest.approx(1.0)

    def test_mrr_second_result_relevant(self):
        mrr = compute_mrr([["x", "a", "b"]], [{"a"}])
        assert mrr == pytest.approx(0.5)

    def test_mrr_not_found(self):
        mrr = compute_mrr([["x", "y"]], [{"a"}])
        assert mrr == pytest.approx(0.0)
