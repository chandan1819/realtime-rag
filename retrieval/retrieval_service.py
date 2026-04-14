"""
Retrieval Layer

Implements:
  - Top-K retrieval
  - MMR (Max Marginal Relevance) for diversity
  - Cross-encoder re-ranking
  - Query rewriting + multi-query expansion
  - Context-aware (session-informed) retrieval
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import numpy as np
from openai import AsyncOpenAI

from config.settings import get_settings
from embedding.embedding_service import EmbeddingService
from retrieval.vector_store import SearchResult, WeaviateVectorStore

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class RetrievedContext:
    results: list[SearchResult]
    query_variants: list[str]
    retrieval_strategy: str


# ---------------------------------------------------------------------------
# Query Rewriting & Expansion
# ---------------------------------------------------------------------------

class QueryExpander:
    """
    Generate N alternative phrasings of the user query using an LLM.
    Multi-query expansion broadens recall without widening top-K per query.
    """

    SYSTEM_PROMPT = (
        "You are a search query optimizer for an educational knowledge base. "
        "Given a student question, generate {n} alternative search queries "
        "that capture the same information need from different angles. "
        "Return ONLY the queries, one per line, no numbering."
    )

    def __init__(self, client: AsyncOpenAI | None = None, n: int = 3):
        self._client = client or AsyncOpenAI(api_key=settings.openai_api_key)
        self.n = n

    async def expand(self, query: str) -> list[str]:
        """Returns [original] + [expanded variants]."""
        try:
            response = await self._client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": self.SYSTEM_PROMPT.format(n=self.n),
                    },
                    {"role": "user", "content": query},
                ],
                temperature=0.4,
                max_tokens=300,
            )
            raw = response.choices[0].message.content or ""
            variants = [q.strip() for q in raw.strip().split("\n") if q.strip()]
            return [query] + variants[: self.n]
        except Exception as exc:
            logger.warning("Query expansion failed: %s", exc)
            return [query]

    async def rewrite(self, query: str, conversation_history: list[dict]) -> str:
        """
        Rewrite the query in context of the conversation to resolve
        references like 'it', 'the above', 'that concept'.
        """
        if not conversation_history:
            return query
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in conversation_history[-4:]
        )
        try:
            response = await self._client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Given a conversation history and a follow-up question, "
                            "rewrite the question as a standalone search query. "
                            "Return ONLY the rewritten query."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"History:\n{history_text}\n\nFollow-up: {query}",
                    },
                ],
                temperature=0.0,
                max_tokens=150,
            )
            return (response.choices[0].message.content or query).strip()
        except Exception:
            return query


# ---------------------------------------------------------------------------
# MMR
# ---------------------------------------------------------------------------

def mmr_rerank(
    query_vec: list[float],
    results: list[SearchResult],
    embeddings: list[list[float]],
    top_k: int,
    lambda_mult: float | None = None,
) -> list[SearchResult]:
    """
    Max Marginal Relevance selects items that are relevant to the query
    AND diverse from each other.

    lambda_mult=1.0 → pure relevance (same as top-k)
    lambda_mult=0.0 → pure diversity
    """
    lmb = lambda_mult if lambda_mult is not None else settings.mmr_lambda
    q = np.array(query_vec, dtype=np.float32)
    embs = [np.array(e, dtype=np.float32) for e in embeddings]

    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom > 0 else 0.0

    selected_indices: list[int] = []
    candidates = list(range(len(results)))

    for _ in range(min(top_k, len(results))):
        best_idx = -1
        best_score = float("-inf")
        for i in candidates:
            relevance = cosine(q, embs[i])
            if selected_indices:
                redundancy = max(cosine(embs[i], embs[j]) for j in selected_indices)
            else:
                redundancy = 0.0
            score = lmb * relevance - (1 - lmb) * redundancy
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx == -1:
            break
        selected_indices.append(best_idx)
        candidates.remove(best_idx)

    return [results[i] for i in selected_indices]


# ---------------------------------------------------------------------------
# Cross-Encoder Re-ranker
# ---------------------------------------------------------------------------

class CrossEncoderReranker:
    """
    Use a cross-encoder to score (query, passage) pairs — much more
    accurate than bi-encoder cosine similarity for final re-ranking.
    Falls back to score-based ordering when sentence-transformers is not installed.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self._model = None
        self._model_name = model_name
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
            self._model = CrossEncoder(model_name)
            logger.info("CrossEncoder loaded: %s", model_name)
        except Exception as exc:
            logger.warning("CrossEncoder unavailable (%s) — using score-based ranking", exc)

    def rerank(
        self, query: str, results: list[SearchResult], top_k: int | None = None
    ) -> list[SearchResult]:
        k = top_k or settings.retrieval_rerank_top_k
        if not results:
            return []
        if self._model is None:
            # Fallback: return top-k by existing score
            return sorted(results, key=lambda r: r.score, reverse=True)[:k]
        pairs = [(query, r.text) for r in results]
        scores = self._model.predict(pairs)
        scored = sorted(zip(scores, results), key=lambda x: x[0], reverse=True)
        reranked = [r for _, r in scored[:k]]
        for (score, _), result in zip(scored[:k], reranked):
            result.score = float(score)
        return reranked


# ---------------------------------------------------------------------------
# Main Retrieval Service
# ---------------------------------------------------------------------------

class RetrievalService:
    """
    Orchestrates the full retrieval pipeline:
      query rewriting → multi-query expansion → hybrid search (parallel) →
      result fusion → MMR → cross-encoder re-ranking
    """

    def __init__(
        self,
        vector_store: WeaviateVectorStore,
        embedding_service: EmbeddingService,
        reranker: CrossEncoderReranker | None = None,
        expander: QueryExpander | None = None,
    ):
        self.store = vector_store
        self.embedder = embedding_service
        self.reranker = reranker or CrossEncoderReranker()
        self.expander = expander or QueryExpander()

    async def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
        conversation_history: list[dict] | None = None,
        use_mmr: bool = True,
        use_reranker: bool = True,
        use_expansion: bool = True,
    ) -> RetrievedContext:
        k = top_k or settings.retrieval_top_k
        history = conversation_history or []

        # 1. Query rewriting (coreference resolution)
        rewritten = await self.expander.rewrite(query, history)

        # 2. Multi-query expansion
        if use_expansion:
            query_variants = await self.expander.expand(rewritten)
        else:
            query_variants = [rewritten]

        # 3. Embed all variants in parallel
        embeddings = await asyncio.gather(
            *[self.embedder.embed_query(q) for q in query_variants]
        )

        # 4. Hybrid search for each variant (parallel)
        search_tasks = [
            asyncio.to_thread(
                self.store.hybrid_search,
                emb,
                qv,
                k * 2,  # over-fetch before re-ranking
                None,
                filters,
            )
            for qv, emb in zip(query_variants, embeddings)
        ]
        search_results_per_query = await asyncio.gather(*search_tasks)

        # 5. Reciprocal Rank Fusion across query variants
        fused = self._reciprocal_rank_fusion(search_results_per_query)

        if not fused:
            return RetrievedContext([], query_variants, "hybrid+mmr+rerank")

        # 6. MMR for diversity
        if use_mmr and len(fused) > k:
            result_texts = [r.text for r in fused]
            result_embeddings = await self.embedder.embed_texts(result_texts)
            fused = mmr_rerank(
                embeddings[0], fused, result_embeddings, k * 2
            )

        # 7. Cross-encoder re-ranking
        if use_reranker:
            final = await asyncio.to_thread(
                self.reranker.rerank, rewritten, fused, k
            )
        else:
            final = fused[:k]

        strategy = "hybrid"
        if use_mmr:
            strategy += "+mmr"
        if use_reranker:
            strategy += "+rerank"

        return RetrievedContext(
            results=final,
            query_variants=query_variants,
            retrieval_strategy=strategy,
        )

    @staticmethod
    def _reciprocal_rank_fusion(
        result_lists: list[list[SearchResult]], k: int = 60
    ) -> list[SearchResult]:
        """Fuse multiple ranked lists using RRF. Returns deduplicated list."""
        scores: dict[str, float] = {}
        best: dict[str, SearchResult] = {}

        for results in result_lists:
            for rank, result in enumerate(results):
                key = f"{result.doc_id}:{result.chunk_index}"
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
                if key not in best or result.score > best[key].score:
                    best[key] = result

        ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [best[key] for key, _ in ordered]
