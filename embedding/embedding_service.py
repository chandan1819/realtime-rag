"""
Embedding Layer

Features:
  - Batch + async embedding generation (OpenAI text-embedding-3-large)
  - Embedding versioning: every model/dim combination gets a version tag
  - Re-indexing strategy via version comparison
  - Retry with exponential back-off
  - Prometheus counters for token usage
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from openai import AsyncOpenAI
from prometheus_client import Counter, Histogram

from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
EMBEDDING_TOKENS = Counter(
    "rag_embedding_tokens_total", "Total tokens sent to embedding API"
)
EMBEDDING_LATENCY = Histogram(
    "rag_embedding_latency_seconds", "Embedding API call latency"
)
EMBEDDING_ERRORS = Counter("rag_embedding_errors_total", "Embedding API errors")


# ---------------------------------------------------------------------------
# Version Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EmbeddingVersion:
    model: str
    dimensions: int
    version_tag: str

    @classmethod
    def current(cls) -> "EmbeddingVersion":
        model = settings.openai_embedding_model
        dims = settings.embedding_dimensions
        tag = hashlib.md5(f"{model}:{dims}".encode()).hexdigest()[:8]
        return cls(model=model, dimensions=dims, version_tag=tag)

    def __str__(self) -> str:
        return f"{self.model}@{self.version_tag}"


class EmbeddingVersionRegistry:
    """
    Tracks which documents have been embedded with which version.
    In production this lives in Redis / a metadata store.
    """

    def __init__(self):
        self._registry: dict[str, str] = {}  # doc_id → version_tag
        self.current = EmbeddingVersion.current()

    def needs_reindex(self, doc_id: str) -> bool:
        stored = self._registry.get(doc_id)
        return stored != self.current.version_tag

    def mark_indexed(self, doc_id: str):
        self._registry[doc_id] = self.current.version_tag

    def stale_doc_ids(self, all_ids: list[str]) -> list[str]:
        return [d for d in all_ids if self.needs_reindex(d)]


# ---------------------------------------------------------------------------
# Embedding Service
# ---------------------------------------------------------------------------

class EmbeddingService:
    """
    Production embedding service with:
      - Exponential back-off retries
      - Batched async calls
      - Token tracking
      - Automatic re-index detection
    """

    def __init__(self, client: AsyncOpenAI | None = None):
        self._client = client or AsyncOpenAI(api_key=settings.openai_api_key)
        self.version = EmbeddingVersion.current()
        self.registry = EmbeddingVersionRegistry()
        self._batch_size = settings.embedding_batch_size

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts, batching automatically."""
        if not texts:
            return []
        batches = [
            texts[i : i + self._batch_size]
            for i in range(0, len(texts), self._batch_size)
        ]
        results: list[list[float]] = []
        tasks = [self._embed_batch(batch) for batch in batches]
        batch_results = await asyncio.gather(*tasks)
        for br in batch_results:
            results.extend(br)
        return results

    async def embed_query(self, query: str) -> list[float]:
        """Single query embedding (no batching overhead)."""
        vecs = await self._embed_batch([query])
        return vecs[0]

    async def embed_chunks(self, chunks: list[Any]) -> list[tuple[Any, list[float]]]:
        """Embed Chunk objects and return (chunk, embedding) pairs."""
        texts = [c.text for c in chunks]
        embeddings = await self.embed_texts(texts)
        return list(zip(chunks, embeddings))

    # ------------------------------------------------------------------

    async def _embed_batch(
        self, texts: list[str], max_retries: int = 5
    ) -> list[list[float]]:
        for attempt in range(max_retries):
            try:
                t0 = time.perf_counter()
                response = await self._client.embeddings.create(
                    model=self.version.model,
                    input=texts,
                    dimensions=self.version.dimensions,
                )
                elapsed = time.perf_counter() - t0
                EMBEDDING_LATENCY.observe(elapsed)
                EMBEDDING_TOKENS.inc(response.usage.total_tokens)

                # Sort by index to guarantee order matches input
                sorted_data = sorted(response.data, key=lambda d: d.index)
                return [d.embedding for d in sorted_data]

            except Exception as exc:
                EMBEDDING_ERRORS.inc()
                wait = 2**attempt + 0.1
                logger.warning(
                    "Embedding attempt %d/%d failed: %s — retrying in %.1fs",
                    attempt + 1, max_retries, exc, wait,
                )
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(wait)

        return []  # unreachable

    @staticmethod
    def normalize(vec: list[float]) -> list[float]:
        arr = np.array(vec, dtype=np.float32)
        norm = np.linalg.norm(arr)
        return (arr / norm).tolist() if norm > 0 else arr.tolist()
