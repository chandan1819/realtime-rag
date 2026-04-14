"""
Evaluation & Monitoring

Metrics:
  - Recall@K, Precision@K (retrieval quality)
  - MRR (Mean Reciprocal Rank)
  - ROUGE-L, BERTScore (response quality)
  - Latency histograms
  - Token usage tracking
  - Prometheus instrumentation
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from prometheus_client import Counter, Histogram, Gauge, Summary

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------

REQUEST_COUNT = Counter(
    "rag_requests_total", "Total API requests", ["endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds",
    "End-to-end request latency",
    ["endpoint"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
)
RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_latency_seconds",
    "Vector search + re-ranking latency",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
)
GENERATION_LATENCY = Histogram(
    "rag_generation_latency_seconds",
    "LLM generation latency",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
)
TOKEN_USAGE = Counter("rag_tokens_total", "LLM tokens used", ["type"])
CACHE_HITS = Counter("rag_cache_hits_total", "Redis cache hits")
CACHE_MISSES = Counter("rag_cache_misses_total", "Redis cache misses")
ACTIVE_SESSIONS = Gauge("rag_active_sessions", "Active WebSocket sessions")
GROUNDING_SCORE = Summary("rag_grounding_score", "Hallucination guard grounding scores")
DOCUMENTS_INDEXED = Counter("rag_documents_indexed_total", "Documents added to vector store")


@asynccontextmanager
async def track_latency(histogram: Histogram, label: str | None = None):
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        if label:
            histogram.labels(label).observe(elapsed)
        else:
            histogram.observe(elapsed)


# ---------------------------------------------------------------------------
# Retrieval Metrics
# ---------------------------------------------------------------------------

@dataclass
class RetrievalEvalResult:
    recall_at_k: float
    precision_at_k: float
    mrr: float
    k: int


def compute_recall_at_k(
    retrieved_ids: list[str], relevant_ids: set[str], k: int
) -> float:
    """Fraction of relevant docs found in top-k retrieved."""
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def compute_precision_at_k(
    retrieved_ids: list[str], relevant_ids: set[str], k: int
) -> float:
    """Fraction of top-k retrieved docs that are relevant."""
    if not retrieved_ids or k == 0:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / k


def compute_mrr(
    retrieved_ids_per_query: list[list[str]],
    relevant_ids_per_query: list[set[str]],
) -> float:
    """Mean Reciprocal Rank across a set of queries."""
    if not retrieved_ids_per_query:
        return 0.0
    rr_sum = 0.0
    for retrieved, relevant in zip(retrieved_ids_per_query, relevant_ids_per_query):
        for rank, doc_id in enumerate(retrieved, 1):
            if doc_id in relevant:
                rr_sum += 1.0 / rank
                break
    return rr_sum / len(retrieved_ids_per_query)


def evaluate_retrieval(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 10,
) -> RetrievalEvalResult:
    return RetrievalEvalResult(
        recall_at_k=compute_recall_at_k(retrieved_ids, relevant_ids, k),
        precision_at_k=compute_precision_at_k(retrieved_ids, relevant_ids, k),
        mrr=compute_mrr([retrieved_ids], [relevant_ids]),
        k=k,
    )


# ---------------------------------------------------------------------------
# Response Quality Scoring
# ---------------------------------------------------------------------------

@dataclass
class QualityScore:
    rouge_l: float
    bertscore_f1: float
    grounding_score: float


def compute_rouge_l(hypothesis: str, reference: str) -> float:
    """Compute ROUGE-L F1 score."""
    try:
        from rouge_score import rouge_scorer  # type: ignore
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        return scores["rougeL"].fmeasure
    except ImportError:
        logger.warning("rouge_score not installed, skipping ROUGE-L")
        return 0.0


async def compute_bertscore(
    hypotheses: list[str], references: list[str]
) -> list[float]:
    """Compute BERTScore F1 (batched)."""
    try:
        import bert_score  # type: ignore
        _, _, f1 = bert_score.score(hypotheses, references, lang="en", verbose=False)
        return f1.tolist()
    except ImportError:
        logger.warning("bert_score not installed, skipping BERTScore")
        return [0.0] * len(hypotheses)


class EvaluationRunner:
    """Offline evaluation: runs a test set and reports aggregate metrics."""

    def __init__(self):
        self.results: list[dict[str, Any]] = []

    async def run_eval(
        self,
        test_cases: list[dict],  # [{query, relevant_doc_ids, reference_answer}]
        retrieval_service: Any,
        llm_service: Any,
    ) -> dict[str, float]:
        retrieved_ids_list: list[list[str]] = []
        relevant_ids_list: list[set[str]] = []
        rouge_scores: list[float] = []

        for case in test_cases:
            ctx = await retrieval_service.retrieve(case["query"])
            ids = [f"{r.doc_id}:{r.chunk_index}" for r in ctx.results]
            retrieved_ids_list.append(ids)
            relevant_ids_list.append(set(case.get("relevant_doc_ids", [])))

            gen = await llm_service.generate(case["query"], ctx.results, stream=False)
            rouge_scores.append(
                compute_rouge_l(gen.answer, case.get("reference_answer", ""))
            )

        mrr = compute_mrr(retrieved_ids_list, relevant_ids_list)
        avg_recall = sum(
            compute_recall_at_k(r, rel, 10)
            for r, rel in zip(retrieved_ids_list, relevant_ids_list)
        ) / max(len(test_cases), 1)
        avg_rouge = sum(rouge_scores) / max(len(rouge_scores), 1)

        report = {
            "mrr": mrr,
            "recall_at_10": avg_recall,
            "avg_rouge_l": avg_rouge,
            "num_cases": len(test_cases),
        }
        logger.info("Evaluation complete: %s", report)
        return report
