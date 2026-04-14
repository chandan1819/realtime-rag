# RAG System Architecture

## End-to-End Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                                          │
│   Web App / Mobile / API Consumer                                            │
│   HTTP POST /query  │  SSE /query/stream  │  WebSocket /ws/{session}         │
└────────────────────────────┬────────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────────┐
│                     LOAD BALANCER  (NGINX / AWS ALB)                         │
└────────────────────────────┬────────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────────┐
│              FASTAPI APPLICATION  (3–50 pods via HPA)                        │
│                                                                              │
│  ┌──────────────────┐  ┌──────────────────┐  ┌───────────────────────────┐  │
│  │  Cache Middleware │  │  Auth Middleware  │  │  Metrics Middleware       │  │
│  │  (Redis TTL 1hr) │  │  (JWT / API key)  │  │  (Prometheus counters)   │  │
│  └────────┬─────────┘  └──────────────────┘  └───────────────────────────┘  │
│           │                                                                  │
│  ┌────────▼──────────────────────────────────────────────────────────────┐  │
│  │                       REQUEST ROUTER                                   │  │
│  │   /query ──► Standard RAG   /query/stream ──► SSE   /ws ──► WebSocket │  │
│  └────────┬──────────────────────────────────────────────────────────────┘  │
└───────────┼──────────────────────────────────────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│                       RAG PIPELINE CORE                                        │
│                                                                                │
│  ┌──────────────────────────────────────────────────────────────────────────┐ │
│  │  1. MEMORY LAYER  (Redis)                                                │ │
│  │     SessionManager.get_history(session_id) → conversation history       │ │
│  │     UserProfile → preferred depth, topics explored                      │ │
│  └──────────────────────────┬───────────────────────────────────────────────┘ │
│                             │                                                  │
│  ┌──────────────────────────▼───────────────────────────────────────────────┐ │
│  │  2. QUERY PROCESSING                                                     │ │
│  │     QueryExpander.rewrite(query, history)   → resolved query             │ │
│  │     QueryExpander.expand(query)             → 3–4 query variants         │ │
│  └──────────────────────────┬───────────────────────────────────────────────┘ │
│                             │  parallel                                        │
│  ┌──────────────────────────▼───────────────────────────────────────────────┐ │
│  │  3. EMBEDDING LAYER  (OpenAI text-embedding-3-large, 3072-dim)           │ │
│  │     EmbeddingService.embed_query() — async, batched, retried             │ │
│  └──────────────────────────┬───────────────────────────────────────────────┘ │
│                             │  parallel searches                               │
│  ┌──────────────────────────▼───────────────────────────────────────────────┐ │
│  │  4. VECTOR STORE  (Weaviate — HNSW + BM25 hybrid, cosine distance)      │ │
│  │     hybrid_search(vector, text, alpha=0.7)  → over-fetched candidates   │ │
│  └──────────────────────────┬───────────────────────────────────────────────┘ │
│                             │                                                  │
│  ┌──────────────────────────▼───────────────────────────────────────────────┐ │
│  │  5. RETRIEVAL FUSION & RANKING                                           │ │
│  │     RRF(results_per_query) → deduplicated merged list                   │ │
│  │     MMR(query_vec, candidates, λ=0.5)      → diverse top-K              │ │
│  │     CrossEncoder.rerank(query, passages)   → final top-5                │ │
│  └──────────────────────────┬───────────────────────────────────────────────┘ │
│                             │                                                  │
│  ┌──────────────────────────▼───────────────────────────────────────────────┐ │
│  │  6. GENERATION LAYER  (GPT-4o)                                           │ │
│  │     ContextBuilder — token-budget-aware context injection                │ │
│  │     LLMService.generate() — structured learning prompt                  │ │
│  │     HallucinationGuard — grounding score check                          │ │
│  │     CitationExtractor  — [SOURCE: ...] parsing                          │ │
│  └──────────────────────────┬───────────────────────────────────────────────┘ │
│                             │                                                  │
│  ┌──────────────────────────▼───────────────────────────────────────────────┐ │
│  │  7. RESPONSE  (streaming SSE / WS chunks / full JSON)                   │ │
│  │     answer + sources + session_id + retrieval_strategy                  │ │
│  └──────────────────────────────────────────────────────────────────────────┘ │
└───────────────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────────────┐
│                       DATA INGESTION PIPELINE  (async)                         │
│                                                                                │
│  Sources: PDF  DOCX  Web  API  DB                                             │
│      │         │      │    │    │                                              │
│      └─────────┴──────┴────┴────┘                                              │
│                         │                                                      │
│              IngestionPipeline.ingest_*()                                      │
│                         │                                                      │
│              DataCleaner  →  DeduplicationFilter  →  MetadataTagger            │
│                         │                                                      │
│              KafkaProducer ──► [rag.documents.raw] ──► KafkaConsumer           │
│                         │                                                      │
│              SemanticChunker / RecursiveChunker                                │
│                         │                                                      │
│              EmbeddingService.embed_chunks() (batch=64)                        │
│                         │                                                      │
│              WeaviateVectorStore.upsert_chunks()                               │
└───────────────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────────────┐
│                     AGENT MODE  (ReAct + RAG hybrid)                           │
│                                                                                │
│  User Query                                                                    │
│      │                                                                         │
│      ▼                                                                         │
│  [RAG Retrieval] ──► inject as system context                                  │
│      │                                                                         │
│      ▼                                                                         │
│  GPT-4o + Tools                                                                │
│   ├─ THINK: Is context sufficient?                                             │
│   ├─ ACT:   call web_search / lookup_definition / calculate                   │
│   └─ OBSERVE: append tool result, loop (max 5 iterations)                     │
│      │                                                                         │
│      ▼                                                                         │
│  Final Answer + Citations + Trace                                              │
└───────────────────────────────────────────────────────────────────────────────┘
```

## Tech Stack Justification

| Component | Choice | Why |
|-----------|--------|-----|
| **API** | FastAPI + uvicorn + uvloop | Async-native, automatic OpenAPI docs, SSE/WS support, fastest Python HTTP stack |
| **Embedding** | OpenAI text-embedding-3-large | SOTA retrieval accuracy, 3072-dim Matryoshka allows dimension reduction, API reliability |
| **Vector DB** | Weaviate | Native hybrid search (HNSW + BM25), horizontal sharding, metadata filtering, no separate keyword engine needed |
| **Chunking** | Semantic + Recursive | Semantic preserves topic coherence; recursive is fast fallback; both benchmarked |
| **Retrieval** | MMR + Cross-encoder rerank | MMR trades off relevance vs diversity; cross-encoders massively improve precision over bi-encoders |
| **Query Expansion** | LLM-based multi-query | Broadens recall by +15–25% with minimal extra cost (gpt-4o-mini) |
| **LLM** | GPT-4o | Best instruction-following, long context (128k), function calling for agents |
| **Cache** | Redis | Sub-ms latency, TTL support, pub/sub for sessions, battle-tested at scale |
| **Streaming** | Kafka | Durable, replayable, enables exactly-once ingestion semantics |
| **Infra** | EKS + Terraform | Managed control plane, HPA for cost-aware scaling, IaC reproducibility |
| **Monitoring** | Prometheus + Grafana | Industry standard, rich ecosystem, alerting via Alertmanager |

## Scaling Strategy

```
10K concurrent users target:
  - Each query: ~150ms retrieval + ~1.5s generation = ~1.65s p95
  - Cached queries (estimated 30–40%): <5ms
  - 10K users × 1 query/10s = 1,000 RPS peak
  - 3 pods × 4 workers × 50 async connections = 600 concurrent streams
  - HPA scales to 50 pods → 10,000 concurrent streams at 70% CPU

Vector DB:
  - Weaviate shards by tenant or doc_id prefix
  - HNSW ef=200 → <5ms p99 for 1M vectors on m6i.xlarge
  - Horizontal: add Weaviate nodes, auto-rebalances

Embedding:
  - Batched (64/req), async, rate-limit-aware retries
  - Can switch to locally-served model (Infinity server) for cost at volume
```

## Performance Targets

| Metric | Target | Achieved by |
|--------|--------|-------------|
| Retrieval p95 | <300ms | HNSW + Redis cache |
| E2E response p95 | <2s | Streaming + parallel retrieval |
| Ingestion throughput | >1000 docs/min | Kafka + batch embedding |
| Cache hit rate | >35% | Redis with 1h TTL on repeated queries |
| Grounding score | >0.85 | Cross-encoder rerank + guardrails |
