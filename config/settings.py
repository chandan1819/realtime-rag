"""
Central configuration for the RAG system.
All environment variables and defaults live here.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # App
    app_name: str = "RAG Learning Assistant"
    debug: bool = False
    log_level: str = "INFO"

    # LLM
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    openai_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 3072  # text-embedding-3-large max

    # Vector DB (Weaviate)
    weaviate_url: str = Field(default="http://localhost:8090", env="WEAVIATE_URL")
    weaviate_api_key: str = Field(default="", env="WEAVIATE_API_KEY")
    vector_index_class: str = "Document"

    # Redis
    redis_url: str = Field(default="redis://localhost:6379", env="REDIS_URL")
    redis_cache_ttl: int = 3600          # 1 hour default
    session_ttl: int = 86400             # 24 hours

    # Kafka
    kafka_bootstrap_servers: str = Field(
        default="localhost:9092", env="KAFKA_BOOTSTRAP_SERVERS"
    )
    kafka_ingestion_topic: str = "rag.documents.raw"
    kafka_embedded_topic: str = "rag.documents.embedded"
    kafka_consumer_group: str = "rag-ingestion-group"

    # Retrieval
    retrieval_top_k: int = 10
    retrieval_rerank_top_k: int = 5
    mmr_lambda: float = 0.5              # diversity vs relevance balance
    hybrid_alpha: float = 0.7            # vector weight vs BM25

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64
    semantic_similarity_threshold: float = 0.8

    # Generation
    max_context_tokens: int = 8000
    max_response_tokens: int = 2048
    temperature: float = 0.3
    streaming: bool = True

    # Performance
    embedding_batch_size: int = 64
    ingestion_workers: int = 4
    request_timeout: float = 30.0

    # Monitoring
    prometheus_port: int = 9090
    enable_tracing: bool = True
    jaeger_endpoint: str = "http://localhost:14268/api/traces"

    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
