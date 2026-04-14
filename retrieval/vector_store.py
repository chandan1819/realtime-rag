"""
Vector Store Layer — Weaviate

Provides:
  - Hybrid search (dense vector + BM25 keyword)
  - Metadata filtering
  - Upsert with versioning
  - Horizontal scaling via Weaviate's distributed mode
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import weaviate
import weaviate.classes as wvc
from weaviate.classes.query import Filter, MetadataQuery

from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

SCHEMA_CLASS = settings.vector_index_class


@dataclass
class SearchResult:
    doc_id: str
    chunk_index: int
    text: str
    score: float
    metadata: dict[str, Any]
    source: str


class WeaviateVectorStore:
    """
    Thin wrapper around Weaviate v4 client.

    Index schema:
      - content        : text  (BM25-indexed)
      - doc_id         : text
      - chunk_index    : int
      - source         : text
      - embedding_ver  : text
      + dynamic metadata fields
      - vector         : float[] (HNSW, cosine distance)
    """

    def __init__(self, client: weaviate.WeaviateClient | None = None):
        if client:
            self._client = client
        else:
            url = settings.weaviate_url  # e.g. "http://localhost:8090"
            parts = url.replace("http://", "").replace("https://", "").split(":")
            host = parts[0]
            port = int(parts[1]) if len(parts) > 1 else 8090
            self._client = weaviate.connect_to_local(host=host, port=port, grpc_port=50051)
        self._ensure_schema()

    def _ensure_schema(self):
        """Create collection if it doesn't exist."""
        if not self._client.collections.exists(SCHEMA_CLASS):
            self._client.collections.create(
                name=SCHEMA_CLASS,
                vectorizer_config=wvc.config.Configure.Vectorizer.none(),  # BYO vectors
                vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
                    distance_metric=wvc.config.VectorDistances.COSINE,
                    ef_construction=200,
                    max_connections=64,
                ),
                properties=[
                    wvc.config.Property(
                        name="content",
                        data_type=wvc.config.DataType.TEXT,
                        tokenization=wvc.config.Tokenization.LOWERCASE,
                    ),
                    wvc.config.Property(name="doc_id", data_type=wvc.config.DataType.TEXT),
                    wvc.config.Property(name="chunk_index", data_type=wvc.config.DataType.INT),
                    wvc.config.Property(name="source", data_type=wvc.config.DataType.TEXT),
                    wvc.config.Property(name="embedding_ver", data_type=wvc.config.DataType.TEXT),
                    wvc.config.Property(name="metadata_json", data_type=wvc.config.DataType.TEXT),
                ],
            )
            logger.info("Created Weaviate collection: %s", SCHEMA_CLASS)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def upsert_chunks(
        self,
        chunks: list[Any],
        embeddings: list[list[float]],
        embedding_version: str,
    ):
        """
        Batch upsert chunks with pre-computed embeddings.
        Weaviate uses the object UUID for idempotent upserts.
        """
        import json
        import uuid

        collection = self._client.collections.get(SCHEMA_CLASS)
        objects = []
        for chunk, vector in zip(chunks, embeddings):
            obj_id = str(
                uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.doc_id}:{chunk.chunk_index}")
            )
            objects.append(
                wvc.data.DataObject(
                    uuid=obj_id,
                    properties={
                        "content": chunk.text,
                        "doc_id": chunk.doc_id,
                        "chunk_index": chunk.chunk_index,
                        "source": chunk.metadata.get("source", ""),
                        "embedding_ver": embedding_version,
                        "metadata_json": json.dumps(chunk.metadata),
                    },
                    vector=vector,
                )
            )

        result = collection.data.insert_many(objects)
        if result.has_errors:
            for err in result.errors.values():
                logger.error("Weaviate upsert error: %s", err)
        logger.info("Upserted %d chunks", len(objects))

    def delete_by_doc_id(self, doc_id: str):
        collection = self._client.collections.get(SCHEMA_CLASS)
        collection.data.delete_many(
            where=Filter.by_property("doc_id").equal(doc_id)
        )

    # ------------------------------------------------------------------
    # Read — Hybrid Search
    # ------------------------------------------------------------------

    def hybrid_search(
        self,
        query_vector: list[float],
        query_text: str,
        top_k: int | None = None,
        alpha: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """
        Hybrid search: alpha blends BM25 (keyword) and vector similarity.
        alpha=1.0 → pure vector, alpha=0.0 → pure BM25.
        """
        import json

        k = top_k or settings.retrieval_top_k
        a = alpha if alpha is not None else settings.hybrid_alpha

        collection = self._client.collections.get(SCHEMA_CLASS)

        weaviate_filter = self._build_filter(filters) if filters else None

        response = collection.query.hybrid(
            query=query_text,
            vector=query_vector,
            alpha=a,
            limit=k,
            return_metadata=MetadataQuery(score=True, explain_score=True),
            filters=weaviate_filter,
        )

        results = []
        for obj in response.objects:
            meta = {}
            try:
                meta = json.loads(obj.properties.get("metadata_json", "{}"))
            except Exception:
                pass
            results.append(
                SearchResult(
                    doc_id=obj.properties["doc_id"],
                    chunk_index=obj.properties.get("chunk_index", 0),
                    text=obj.properties["content"],
                    score=obj.metadata.score or 0.0,
                    metadata=meta,
                    source=obj.properties.get("source", ""),
                )
            )
        return results

    def vector_search(
        self,
        query_vector: list[float],
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        import json

        k = top_k or settings.retrieval_top_k
        collection = self._client.collections.get(SCHEMA_CLASS)
        weaviate_filter = self._build_filter(filters) if filters else None

        response = collection.query.near_vector(
            near_vector=query_vector,
            limit=k,
            return_metadata=MetadataQuery(distance=True),
            filters=weaviate_filter,
        )

        results = []
        for obj in response.objects:
            meta = {}
            try:
                meta = json.loads(obj.properties.get("metadata_json", "{}"))
            except Exception:
                pass
            results.append(
                SearchResult(
                    doc_id=obj.properties["doc_id"],
                    chunk_index=obj.properties.get("chunk_index", 0),
                    text=obj.properties["content"],
                    score=1.0 - (obj.metadata.distance or 0.0),
                    metadata=meta,
                    source=obj.properties.get("source", ""),
                )
            )
        return results

    # ------------------------------------------------------------------

    @staticmethod
    def _build_filter(filters: dict[str, Any]) -> Filter | None:
        """Convert {field: value} dict to Weaviate filter chain."""
        chain = None
        for field_name, value in filters.items():
            f = Filter.by_property(field_name).equal(value)
            chain = f if chain is None else chain & f
        return chain

    def close(self):
        self._client.close()
