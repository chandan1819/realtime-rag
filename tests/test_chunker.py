"""Unit tests for chunking strategies."""
import pytest
from chunking.semantic_chunker import RecursiveChunker, SemanticChunker


SAMPLE_TEXT = """
Machine learning is a subset of artificial intelligence. It enables systems to learn from data.
Neural networks are inspired by the human brain. They consist of layers of interconnected nodes.
Deep learning uses many layers to extract hierarchical features. This allows solving complex tasks.
Transformers revolutionized NLP. They use attention mechanisms to process sequences in parallel.
BERT and GPT are prominent transformer architectures. They are pre-trained on large corpora.
""".strip()


class TestRecursiveChunker:
    def test_basic_split(self):
        chunker = RecursiveChunker(max_chunk_tokens=50, overlap_tokens=10)
        chunks = chunker.chunk(SAMPLE_TEXT, doc_id="test-doc")
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.doc_id == "test-doc"
            assert len(chunk.text) > 0

    def test_chunk_indices_sequential(self):
        chunker = RecursiveChunker(max_chunk_tokens=50)
        chunks = chunker.chunk(SAMPLE_TEXT, doc_id="doc-1")
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_short_text_single_chunk(self):
        chunker = RecursiveChunker(max_chunk_tokens=1000)
        chunks = chunker.chunk("Hello world.", doc_id="short")
        assert len(chunks) == 1

    def test_metadata_strategy(self):
        chunker = RecursiveChunker()
        chunks = chunker.chunk(SAMPLE_TEXT, doc_id="meta-test")
        for chunk in chunks:
            assert chunk.metadata.get("strategy") == "recursive"


class TestSemanticChunker:
    def _mock_embed_fn(self, texts):
        import numpy as np
        rng = np.random.default_rng(42)
        return [rng.random(128).tolist() for _ in texts]

    def test_basic_split(self):
        chunker = SemanticChunker(
            embed_fn=self._mock_embed_fn,
            similarity_threshold=0.5,
        )
        chunks = chunker.chunk(SAMPLE_TEXT, doc_id="sem-doc")
        assert len(chunks) > 0

    def test_empty_text(self):
        chunker = SemanticChunker(embed_fn=self._mock_embed_fn)
        chunks = chunker.chunk("", doc_id="empty")
        assert chunks == []

    def test_single_sentence(self):
        chunker = SemanticChunker(embed_fn=self._mock_embed_fn)
        chunks = chunker.chunk("Just one sentence.", doc_id="one")
        assert len(chunks) == 1
