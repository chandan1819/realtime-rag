"""
Adaptive Chunking Layer

Implements two strategies compared side-by-side:
  1. SemanticChunker  — splits on sentence-embedding similarity drops
  2. RecursiveChunker — LangChain-style recursive character splitting

Both produce Chunk objects with full provenance metadata.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from config.settings import get_settings

settings = get_settings()


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        return len(self.text) // 4  # rough 4-chars-per-token heuristic


# ---------------------------------------------------------------------------
# Semantic Chunker
# ---------------------------------------------------------------------------

class SemanticChunker:
    """
    Split text where the semantic similarity between consecutive sentence
    embeddings drops below a threshold.  This preserves topic coherence
    better than fixed-size windows.

    Algorithm:
      1. Split into sentences.
      2. Embed sentences in batch.
      3. Compute cosine similarity between adjacent pairs.
      4. Insert a boundary wherever similarity < threshold.
      5. Merge small segments with their neighbour.
    """

    def __init__(
        self,
        embed_fn: Callable[[list[str]], list[list[float]]],
        similarity_threshold: float | None = None,
        max_chunk_tokens: int | None = None,
        min_chunk_tokens: int = 50,
        overlap_sentences: int = 1,
    ):
        self.embed_fn = embed_fn
        self.similarity_threshold = (
            similarity_threshold or settings.semantic_similarity_threshold
        )
        self.max_chunk_tokens = max_chunk_tokens or settings.chunk_size
        self.min_chunk_tokens = min_chunk_tokens
        self.overlap_sentences = overlap_sentences

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        sentences = self._split_sentences(text)
        if len(sentences) == 0:
            return []
        if len(sentences) == 1:
            return [self._make_chunk(sentences, 0, doc_id, 0, text)]

        embeddings = self.embed_fn(sentences)
        boundaries = self._find_boundaries(embeddings)
        raw_chunks = self._group_sentences(sentences, boundaries)
        chunks = self._merge_small(raw_chunks)
        return self._build_chunk_objects(chunks, doc_id, text)

    # ------------------------------------------------------------------
    def _split_sentences(self, text: str) -> list[str]:
        # Basic rule-based splitter; replace with spaCy sentencizer in prod
        raw = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in raw if s.strip()]

    def _find_boundaries(self, embeddings: list[list[float]]) -> list[int]:
        boundaries: list[int] = [0]
        for i in range(1, len(embeddings)):
            sim = self._cosine(embeddings[i - 1], embeddings[i])
            if sim < self.similarity_threshold:
                boundaries.append(i)
        boundaries.append(len(embeddings))
        return boundaries

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        va, vb = np.array(a), np.array(b)
        denom = np.linalg.norm(va) * np.linalg.norm(vb)
        return float(np.dot(va, vb) / denom) if denom > 0 else 0.0

    def _group_sentences(
        self, sentences: list[str], boundaries: list[int]
    ) -> list[list[str]]:
        groups: list[list[str]] = []
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            group = sentences[start:end]
            # Add overlap from previous group
            if i > 0 and self.overlap_sentences:
                overlap = sentences[max(start - self.overlap_sentences, 0):start]
                group = overlap + group
            groups.append(group)
        return groups

    def _merge_small(self, groups: list[list[str]]) -> list[list[str]]:
        """Merge groups that are below min_chunk_tokens into the next group."""
        merged: list[list[str]] = []
        buffer: list[str] = []
        for group in groups:
            buffer.extend(group)
            tokens = len(" ".join(buffer)) // 4
            if tokens >= self.min_chunk_tokens:
                merged.append(buffer)
                buffer = []
        if buffer:
            if merged:
                merged[-1].extend(buffer)
            else:
                merged.append(buffer)
        return merged

    def _build_chunk_objects(
        self, groups: list[list[str]], doc_id: str, original_text: str
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        cursor = 0
        for idx, sentences in enumerate(groups):
            text = " ".join(sentences)
            start = original_text.find(sentences[0], cursor)
            if start == -1:
                start = cursor
            end = start + len(text)
            chunks.append(
                Chunk(
                    text=text,
                    doc_id=doc_id,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    metadata={"strategy": "semantic"},
                )
            )
            cursor = end
        return chunks

    def _make_chunk(
        self, sentences: list[str], idx: int, doc_id: str, start: int, text: str
    ) -> Chunk:
        content = " ".join(sentences)
        return Chunk(
            text=content,
            doc_id=doc_id,
            chunk_index=idx,
            start_char=start,
            end_char=start + len(content),
            metadata={"strategy": "semantic"},
        )


# ---------------------------------------------------------------------------
# Recursive Character Chunker
# ---------------------------------------------------------------------------

class RecursiveChunker:
    """
    Hierarchical splitting: try paragraph breaks first, then sentences,
    then words — stopping once every chunk is ≤ max_tokens.

    Overlap is added by re-including the tail of the previous chunk.
    """

    SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        max_chunk_tokens: int | None = None,
        overlap_tokens: int | None = None,
    ):
        self.max_chars = (max_chunk_tokens or settings.chunk_size) * 4
        self.overlap_chars = (overlap_tokens or settings.chunk_overlap) * 4

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        raw_chunks = self._split(text, self.SEPARATORS)
        return self._build_chunk_objects(raw_chunks, doc_id, text)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if not separators:
            return self._fixed_split(text)

        sep = separators[0]
        remaining = separators[1:]

        if sep == "":
            return self._fixed_split(text)

        splits = text.split(sep)
        merged: list[str] = []
        buffer = ""
        for part in splits:
            candidate = buffer + sep + part if buffer else part
            if len(candidate) > self.max_chars:
                if buffer:
                    merged.append(buffer)
                # Recurse if still too big
                if len(part) > self.max_chars:
                    merged.extend(self._split(part, remaining))
                    buffer = ""
                else:
                    buffer = part
            else:
                buffer = candidate
        if buffer:
            merged.append(buffer)
        return merged

    def _fixed_split(self, text: str) -> list[str]:
        chunks = []
        for i in range(0, len(text), self.max_chars - self.overlap_chars):
            chunks.append(text[i : i + self.max_chars])
        return chunks

    def _build_chunk_objects(
        self, raw: list[str], doc_id: str, original_text: str
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        cursor = 0
        for idx, text in enumerate(raw):
            start = original_text.find(text.lstrip(), cursor)
            if start == -1:
                start = cursor
            end = start + len(text)
            # Prepend overlap from previous chunk
            if chunks and self.overlap_chars:
                prev = chunks[-1].text
                overlap = prev[-self.overlap_chars:]
                text = overlap + text
                start = max(0, start - self.overlap_chars)
            chunks.append(
                Chunk(
                    text=text,
                    doc_id=doc_id,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    metadata={"strategy": "recursive"},
                )
            )
            cursor = end
        return chunks
