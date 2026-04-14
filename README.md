# realtime-rag

> **Production-grade Real-Time Retrieval-Augmented Generation (RAG) pipeline** built for learning use cases — Q&A, tutoring, and knowledge assistants.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com)
[![Weaviate](https://img.shields.io/badge/Weaviate-1.24-orange.svg)](https://weaviate.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI/CD](https://github.com/chandan1819/realtime-rag/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/chandan1819/realtime-rag/actions)

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quick Start (Local)](#quick-start-local)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Components Deep Dive](#components-deep-dive)
  - [Ingestion](#1-ingestion-layer)
  - [Chunking](#2-chunking-strategies)
  - [Embedding](#3-embedding-layer)
  - [Vector Store](#4-vector-store)
  - [Retrieval](#5-retrieval-layer)
  - [Generation](#6-generation-layer)
  - [Memory](#7-memory--personalization)
  - [Agent](#8-react-agent)
  - [Evaluation](#9-evaluation--monitoring)
- [Deployment](#deployment)
  - [Docker Compose (Production)](#docker-compose-production)
  - [Kubernetes on EKS](#kubernetes-on-eks)
  - [Terraform Infrastructure](#terraform-infrastructure)
- [CI/CD Pipeline](#cicd-pipeline)
- [Performance & Scaling](#performance--scaling)
- [Trade-offs & Alternatives](#trade-offs--alternatives)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

`realtime-rag` is a full-stack, production-ready RAG system designed around three core goals:

| Goal | How |
|------|-----|
| **Low latency** | <300ms retrieval, <2s end-to-end response |
| **Scalability** | Supports 1M+ documents, 10K+ concurrent users |
| **Learning-optimised** | Pedagogical prompts, source citations, session memory, feedback loop |

The system combines **hybrid vector + keyword search**, **multi-query expansion**, **MMR diversity ranking**, **cross-encoder re-ranking**, and **streaming responses** into a single cohesive pipeline.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                                 │
│     REST  │  SSE Streaming  │  WebSocket                           │
└─────────────────────────┬──────────────────────────────────────────┘
                          │
              ┌───────────▼────────────┐
              │   NGINX Load Balancer  │
              └───────────┬────────────┘
                          │
              ┌───────────▼──────────────────────────────┐
              │  FastAPI  (3 – 50 pods via HPA)           │
              │  ┌──────────┐ ┌───────────┐ ┌─────────┐  │
              │  │  Cache   │ │   Auth    │ │ Metrics │  │
              │  │Middleware│ │Middleware │ │  /prom  │  │
              │  └──────────┘ └───────────┘ └─────────┘  │
              └───────────┬──────────────────────────────┘
                          │
        ┌─────────────────▼──────────────────────┐
        │         RAG PIPELINE CORE               │
        │                                         │
        │  Redis Session ──► Query Rewrite        │
        │        ──► Multi-Query Expand           │
        │        ──► Embed (batch, async)         │
        │        ──► Weaviate Hybrid Search       │
        │        ──► RRF Fusion                   │
        │        ──► MMR Diversity                │
        │        ──► Cross-Encoder Rerank         │
        │        ──► GPT-4o (stream)              │
        │        ──► Guardrails + Citations       │
        └─────────────────────────────────────────┘

┌──────────────────────────────────────────────────┐
│         INGESTION PIPELINE  (async)              │
│  PDF / DOCX / Web / API                          │
│    → Clean → Dedup → Tag                        │
│    → Kafka  →  Chunk  →  Embed  →  Weaviate     │
└──────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────┐
│        REACT AGENT  (tool-augmented RAG)         │
│  RAG context → GPT-4o + Tools → Answer          │
│  Tools: web_search │ calculator │ definitions   │
└──────────────────────────────────────────────────┘
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full annotated diagram and tech-stack justification table.

---

## Features

### Core RAG
- **Multi-source ingestion** — PDF, DOCX, web pages, plain text
- **Semantic chunking** — splits on embedding-similarity boundaries (not fixed size)
- **Recursive chunking** — hierarchical fallback for non-prose content
- **Hybrid search** — dense vectors (HNSW) + BM25 keyword, tunable `alpha`
- **Multi-query expansion** — LLM generates query variants to boost recall
- **Reciprocal Rank Fusion** — fuses results from all query variants without score normalisation issues
- **MMR (Max Marginal Relevance)** — balances relevance vs diversity in retrieved chunks
- **Cross-encoder re-ranking** — much higher precision than bi-encoder cosine similarity
- **Streaming responses** — SSE and WebSocket for real-time token delivery
- **Source citations** — `[SOURCE: ...]` inline markers, extracted and returned

### Production Engineering
- **Redis caching** — content-hash keyed, 1-hour TTL, `X-Cache` headers
- **Hallucination guardrails** — post-generation grounding check via a secondary LLM call
- **Embedding versioning** — tracks which documents need re-indexing after model changes
- **Kafka streaming ingestion** — durable, replayable, with in-memory fallback for local dev
- **Session memory** — Redis-backed conversation history + user learning profile
- **Feedback loop** — thumbs up/down stored for offline quality improvement
- **Prometheus metrics** — latency histograms, token counters, cache rates, grounding scores
- **ReAct agent** — augments RAG with tool calling (web search, calculator, definitions)

---

## Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| API | FastAPI + uvicorn + uvloop | Async-native, fastest Python HTTP stack |
| Embedding | OpenAI `text-embedding-3-large` | SOTA retrieval accuracy, 3072-dim Matryoshka |
| Vector DB | Weaviate (HNSW + BM25) | Native hybrid search, no extra keyword engine |
| LLM | GPT-4o | Best instruction-following, 128k context, function calling |
| Cache | Redis | Sub-ms latency, TTL, pub/sub for sessions |
| Streaming | Apache Kafka | Durable, replayable, exactly-once semantics |
| Monitoring | Prometheus + Grafana | Industry standard, alerting via Alertmanager |
| Infra | EKS + Terraform | Managed control plane, IaC reproducibility |
| CI/CD | GitHub Actions | Native integration, matrix builds, GHCR |

---

## Project Structure

```
realtime-rag/
│
├── api/                        # FastAPI application
│   ├── main.py                 # App entrypoint, lifespan, all routes
│   ├── models.py               # Pydantic request/response schemas
│   ├── routes/                 # (extensible route modules)
│   └── middleware/
│       └── cache.py            # Redis response caching middleware
│
├── ingestion/
│   └── ingestion_pipeline.py   # PDF/DOCX/web extractors, Kafka producer/consumer,
│                               # DataCleaner, DeduplicationFilter, MetadataTagger
│
├── chunking/
│   └── semantic_chunker.py     # SemanticChunker + RecursiveChunker
│
├── embedding/
│   └── embedding_service.py    # Batched async embeddings, versioning, retry
│
├── retrieval/
│   ├── vector_store.py         # Weaviate v4 wrapper — hybrid search, upsert, filter
│   └── retrieval_service.py    # QueryExpander, MMR, CrossEncoderReranker,
│                               # RetrievalService (full orchestration)
│
├── generation/
│   └── llm_service.py          # ContextBuilder, LLMService, HallucinationGuard,
│                               # CitationExtractor, prompt templates
│
├── memory/
│   └── session_manager.py      # Redis session history + UserProfile
│
├── agents/
│   └── react_agent.py          # ReActAgent, ToolRegistry, FeedbackLogger
│
├── evaluation/
│   └── metrics.py              # Recall@K, Precision@K, MRR, ROUGE-L, Prometheus
│
├── config/
│   └── settings.py             # Centralised Pydantic settings, all env vars
│
├── infra/
│   ├── docker/
│   │   ├── Dockerfile
│   │   ├── docker-compose.yml          # Full production stack
│   │   ├── docker-compose.local.yml    # Local dev (Weaviate + Redis only)
│   │   └── prometheus.yml
│   ├── kubernetes/
│   │   └── deployment.yaml     # Deployment, HPA, Service, Ingress, PDB
│   └── terraform/
│       ├── main.tf             # EKS, VPC, ElastiCache, MSK, Helm releases
│       └── variables.tf
│
├── tests/
│   ├── test_chunker.py
│   ├── test_retrieval.py
│   └── test_api.py
│
├── .github/workflows/
│   └── ci-cd.yml               # Lint → Test → Build → Deploy to EKS
│
├── ARCHITECTURE.md             # Full architecture diagram + trade-offs
├── requirements.txt            # All production dependencies
├── requirements-local.txt      # Minimal local dev dependencies
├── setup_local.sh              # One-command local setup script
└── .env.example                # Environment variable template
```

---

## Quick Start (Local)

### Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.12+ |
| Docker Desktop | 4.x+ |
| OpenAI API Key | — |

### 1. Clone

```bash
git clone https://github.com/chandan1819/realtime-rag.git
cd realtime-rag
```

### 2. Configure environment

```bash
cp .env.example .env
# Open .env and set your OPENAI_API_KEY
```

`.env` contents:

```env
OPENAI_API_KEY=sk-...
WEAVIATE_URL=http://localhost:8090
REDIS_URL=redis://localhost:6379
```

### 3. Create virtual environment & install dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-local.txt
```

### 4. Start infrastructure (Weaviate + Redis)

```bash
docker compose -f infra/docker/docker-compose.local.yml up -d
```

Verify services are healthy:

```bash
curl http://localhost:8090/v1/.well-known/ready   # → {}
docker exec <redis-container> redis-cli ping      # → PONG
```

### 5. Start the API server

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

**Open the interactive docs:** http://localhost:8000/docs

---

## API Reference

### `GET /health`

Returns server status.

```bash
curl http://localhost:8000/health
```

```json
{ "status": "ok", "version": "1.0.0" }
```

---

### `POST /ingest`

Ingest documents (files or URLs) into the vector store.

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"sources": ["/path/to/lecture.pdf", "https://example.com/article"]}'
```

```json
{
  "ingested": ["/path/to/lecture.pdf"],
  "skipped": [],
  "errors": []
}
```

---

### `POST /query`

Ask a question. Returns the full answer once generation is complete.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the attention mechanism in transformers?",
    "session_id": "abc123",
    "user_id": "user_42",
    "top_k": 5,
    "use_agent": false
  }'
```

```json
{
  "session_id": "abc123",
  "answer": "The attention mechanism allows the model to...\n[SOURCE: lecture.pdf]",
  "sources": ["lecture.pdf"],
  "retrieval_strategy": "hybrid+mmr+rerank"
}
```

**Request fields:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `question` | string | ✅ | The student's question (max 2000 chars) |
| `session_id` | string | ❌ | Conversation session ID (auto-generated if omitted) |
| `user_id` | string | ❌ | User ID for profile tracking |
| `filters` | object | ❌ | Metadata filters, e.g. `{"source_type": "pdf"}` |
| `top_k` | int | ❌ | Number of chunks to retrieve (default: 5, max: 20) |
| `use_agent` | bool | ❌ | Use ReAct agent with tool calling (default: false) |

---

### `POST /query/stream`

Same as `/query` but streams the response as **Server-Sent Events**.

```bash
curl -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain backpropagation step by step"}' \
  --no-buffer
```

```
data: {"chunk": "Backpropagation is"}
data: {"chunk": " the algorithm used"}
data: {"chunk": " to train neural networks..."}
data: {"done": true, "session_id": "xyz789"}
```

---

### `WS /ws/{session_id}`

Bidirectional WebSocket chat.

```javascript
const ws = new WebSocket("ws://localhost:8000/ws/my-session");

ws.onopen = () => ws.send(JSON.stringify({ question: "What is gradient descent?" }));

ws.onmessage = (e) => {
  const data = JSON.parse(e.data);
  if (data.type === "chunk") process.stdout.write(data.content);
  if (data.type === "done") console.log("\nDone.");
};
```

---

### `POST /feedback`

Submit thumbs up/down on an answer to power the feedback loop.

```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "abc123",
    "query": "What is attention?",
    "answer": "Attention is a mechanism...",
    "rating": 1,
    "comment": "Clear and concise!"
  }'
```

`rating`: `1` = positive, `-1` = negative.

---

### `GET /metrics`

Prometheus metrics endpoint — scrape with your Prometheus server.

---

## Configuration

All settings live in `config/settings.py` and are controlled by environment variables (or `.env`).

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | **Required.** OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o` | LLM model for generation |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model |
| `EMBEDDING_DIMENSIONS` | `3072` | Embedding vector size |
| `WEAVIATE_URL` | `http://localhost:8090` | Weaviate endpoint |
| `REDIS_URL` | `redis://localhost:6379` | Redis endpoint |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Kafka brokers (optional) |
| `RETRIEVAL_TOP_K` | `10` | Chunks fetched before re-ranking |
| `RETRIEVAL_RERANK_TOP_K` | `5` | Final chunks passed to LLM |
| `HYBRID_ALPHA` | `0.7` | Vector weight in hybrid search (0=BM25, 1=vector) |
| `MMR_LAMBDA` | `0.5` | Relevance vs diversity (0=diverse, 1=relevant) |
| `MAX_CONTEXT_TOKENS` | `8000` | Token budget for retrieved context |
| `MAX_RESPONSE_TOKENS` | `2048` | Max LLM response tokens |
| `TEMPERATURE` | `0.3` | LLM sampling temperature |
| `REDIS_CACHE_TTL` | `3600` | Response cache TTL in seconds |
| `EMBEDDING_BATCH_SIZE` | `64` | Texts per embedding API call |

---

## Components Deep Dive

### 1. Ingestion Layer

**File:** `ingestion/ingestion_pipeline.py`

```
Source Files/URLs
      │
      ▼
┌─────────────┐    ┌─────────────┐    ┌──────────────┐
│  Extractors │ →  │ DataCleaner │ →  │ Deduplication│
│ PDF/DOCX/Web│    │ whitespace  │    │ SHA-256 hash │
└─────────────┘    │ ctrl chars  │    └──────┬───────┘
                   │ truncation  │           │
                   └─────────────┘    ┌──────▼───────┐
                                      │MetadataTagger│
                                      │ word_count   │
                                      │ language     │
                                      └──────┬───────┘
                                             │
                                      ┌──────▼───────┐
                                      │ Kafka / Queue│
                                      └──────────────┘
```

- **PDFExtractor** — PyMuPDF, preserves page structure
- **DocxExtractor** — python-docx, paragraph-level extraction
- **WebExtractor** — BeautifulSoup, strips nav/footer/scripts, prefers `<article>` / `<main>`
- **DeduplicationFilter** — content-addressable SHA-256 ID; swap for Redis SET in production
- **MetadataTagger** — adds `char_count`, `word_count`, `language`, `version`

---

### 2. Chunking Strategies

**File:** `chunking/semantic_chunker.py`

#### SemanticChunker

Inserts boundaries where the cosine similarity between consecutive sentence embeddings drops below `semantic_similarity_threshold` (default `0.8`). Preserves topic coherence.

```python
from chunking.semantic_chunker import SemanticChunker
from embedding.embedding_service import EmbeddingService

async def embed_fn(texts):
    return await EmbeddingService().embed_texts(texts)

chunker = SemanticChunker(embed_fn=embed_fn, similarity_threshold=0.8)
chunks = chunker.chunk(document_text, doc_id="my-doc")
```

#### RecursiveChunker

Hierarchical splitting: tries `\n\n` → `\n` → `. ` → ` ` → character, stopping when every chunk fits within `max_chunk_tokens`. Faster, no embedding required.

```python
from chunking.semantic_chunker import RecursiveChunker

chunker = RecursiveChunker(max_chunk_tokens=512, overlap_tokens=64)
chunks = chunker.chunk(document_text, doc_id="my-doc")
```

| Strategy | Pros | Cons |
|----------|------|------|
| Semantic | Best topic coherence, adaptive size | Requires embedding call |
| Recursive | Fast, no API cost | May cut mid-sentence |

---

### 3. Embedding Layer

**File:** `embedding/embedding_service.py`

- Batches texts (default 64 per call) to maximise throughput
- Exponential back-off retry (up to 5 attempts)
- **Embedding versioning**: each `(model, dimensions)` pair gets a version tag; `EmbeddingVersionRegistry.needs_reindex(doc_id)` tells you which documents are stale after a model change

```python
service = EmbeddingService()
vectors = await service.embed_texts(["What is ML?", "Deep learning basics"])
query_vec = await service.embed_query("Explain transformers")
```

---

### 4. Vector Store

**File:** `retrieval/vector_store.py`

Weaviate v4 with:
- **HNSW index** — `ef_construction=200`, `max_connections=64`, cosine distance
- **BM25** — tokenized on `content` field
- **Hybrid search** with configurable `alpha`
- **Metadata filtering** — filter by `source_type`, `doc_id`, etc.

```python
store = WeaviateVectorStore()

# Upsert
store.upsert_chunks(chunks, embeddings, embedding_version="abc123")

# Hybrid search with metadata filter
results = store.hybrid_search(
    query_vector=vec,
    query_text="attention mechanism",
    top_k=10,
    alpha=0.7,
    filters={"source_type": "pdf"}
)
```

---

### 5. Retrieval Layer

**File:** `retrieval/retrieval_service.py`

Full retrieval pipeline in one `retrieve()` call:

```
User Query
    │
    ├─► QueryExpander.rewrite()        — resolve pronouns/references using history
    │
    ├─► QueryExpander.expand()         — generate 3 alternative phrasings (gpt-4o-mini)
    │
    ├─► EmbeddingService.embed_query() — embed all variants (parallel)
    │
    ├─► WeaviateVectorStore.hybrid_search() × N — parallel search per variant
    │
    ├─► Reciprocal Rank Fusion         — merge + deduplicate results
    │
    ├─► mmr_rerank()                   — MMR diversity selection
    │
    └─► CrossEncoderReranker.rerank()  — final precision boost
```

```python
service = RetrievalService(vector_store, embedding_service)
context = await service.retrieve(
    query="How does BERT work?",
    conversation_history=history,
    use_mmr=True,
    use_reranker=True,
    use_expansion=True,
)
print(context.results)           # list[SearchResult]
print(context.query_variants)    # all query phrasings used
print(context.retrieval_strategy) # "hybrid+mmr+rerank"
```

---

### 6. Generation Layer

**File:** `generation/llm_service.py`

- **ContextBuilder** — fills token budget (`max_context_tokens=8000`) with top-scored chunks; truncates gracefully
- **Prompt templates** — `SYSTEM_TEMPLATE` injects context; `LEARNING_USER_TEMPLATE` structures the student Q&A format; `FOLLOWUP_USER_TEMPLATE` for conversation continuity
- **HallucinationGuard** — sends a secondary gpt-4o-mini call to compute a `grounding_score`; appends an uncertainty disclaimer if score < 0.6
- **CitationExtractor** — parses `[SOURCE: ...]` markers, returns clean text + deduplicated source list

```python
llm = LLMService()

# Non-streaming
result = await llm.generate(question, retrieved_results, stream=False)
print(result.answer, result.sources, result.grounding_score)

# Streaming
async for chunk in await llm.generate(question, retrieved_results, stream=True):
    print(chunk, end="", flush=True)
```

---

### 7. Memory & Personalization

**File:** `memory/session_manager.py`

Redis-backed, TTL-controlled:

| Key Pattern | Value | TTL |
|-------------|-------|-----|
| `session:{id}:history` | JSON list of messages | 24 hours |
| `user:{id}:profile` | JSON UserProfile | 30 days |
| `session:{id}:user_id` | string | 24 hours |

```python
mgr = SessionManager()

# Conversation history
await mgr.add_message(session_id, Message(role="user", content="What is ML?"))
history = await mgr.get_history(session_id)

# User profile
profile = await mgr.get_profile(user_id)   # topics, depth preference
await mgr.record_interaction(user_id, topic="machine learning")
```

---

### 8. ReAct Agent

**File:** `agents/react_agent.py`

Hybrid RAG + ReAct loop (max 5 iterations):

```
RAG retrieval → inject as system context
      │
      ▼
GPT-4o  ┌── THINK: Is context sufficient?
        ├── ACT:    call tool (web_search / calculate / lookup_definition)
        ├── OBSERVE: append tool result, loop
        └── RESPOND: final answer + citations
```

Built-in tools:
- **`web_search`** — SerpAPI / Brave (stub; plug in your key)
- **`calculate`** — AST-safe math expression evaluator
- **`lookup_definition`** — Wikipedia / dictionary (stub)

Registering a custom tool:

```python
registry = ToolRegistry()

@registry.register({
    "type": "function",
    "function": {
        "name": "get_course_syllabus",
        "description": "Fetch the syllabus for a given course code",
        "parameters": {
            "type": "object",
            "properties": {"course_code": {"type": "string"}},
            "required": ["course_code"]
        }
    }
})
async def get_course_syllabus(course_code: str) -> str:
    return db.fetch_syllabus(course_code)
```

---

### 9. Evaluation & Monitoring

**File:** `evaluation/metrics.py`

**Retrieval metrics:**

```python
from evaluation.metrics import evaluate_retrieval

result = evaluate_retrieval(
    retrieved_ids=["doc1:0", "doc2:1", "doc3:0"],
    relevant_ids={"doc1:0", "doc3:0"},
    k=10
)
print(result.recall_at_k)    # 1.0
print(result.precision_at_k) # 0.67
print(result.mrr)            # 1.0
```

**Prometheus metrics exposed at `/metrics`:**

| Metric | Type | Description |
|--------|------|-------------|
| `rag_requests_total` | Counter | Requests by endpoint + status |
| `rag_request_latency_seconds` | Histogram | End-to-end latency |
| `rag_retrieval_latency_seconds` | Histogram | Vector search latency |
| `rag_generation_latency_seconds` | Histogram | LLM latency |
| `rag_tokens_total` | Counter | LLM tokens used |
| `rag_cache_hits_total` | Counter | Redis cache hits |
| `rag_grounding_score` | Summary | Hallucination guard scores |
| `rag_documents_indexed_total` | Counter | Documents added to Weaviate |

---

## Deployment

### Docker Compose (Production)

Runs the full stack: API × 3, Weaviate, Redis, Kafka, Prometheus, Grafana.

```bash
cp .env.example .env   # fill in OPENAI_API_KEY
docker compose -f infra/docker/docker-compose.yml up -d
```

| Service | URL |
|---------|-----|
| RAG API | http://localhost:8000 |
| Grafana | http://localhost:3000 (admin / admin) |
| Prometheus | http://localhost:9090 |
| Weaviate | http://localhost:8090 |

---

### Kubernetes on EKS

```bash
# 1. Update kubeconfig
aws eks update-kubeconfig --name rag-system-cluster --region us-east-1

# 2. Create namespace + secrets
kubectl apply -f infra/kubernetes/deployment.yaml

# 3. Set your OpenAI key
kubectl create secret generic rag-secrets \
  --from-literal=OPENAI_API_KEY=sk-... \
  -n rag-system

# 4. Watch rollout
kubectl rollout status deployment/rag-api -n rag-system
```

HPA scales from **3 → 50 pods** based on CPU (70%) and memory (80%) utilisation.

---

### Terraform Infrastructure

Provisions on AWS: EKS cluster, VPC, ElastiCache Redis, MSK Kafka, NGINX Ingress, cert-manager, Prometheus stack.

```bash
cd infra/terraform

# Initialise
terraform init

# Preview
terraform plan -var="aws_region=us-east-1"

# Apply
terraform apply -var="aws_region=us-east-1"
```

**What gets created:**

| Resource | Details |
|----------|---------|
| EKS Cluster | v1.29, managed node groups (m6i.xlarge × 3–20) |
| GPU Node Group | g4dn.xlarge × 0–5 (for local embedding models) |
| ElastiCache | Redis r7g.large |
| MSK | Kafka 3.5.1, 3 brokers, 1TB storage |
| NGINX Ingress | LoadBalancer type |
| cert-manager | Let's Encrypt TLS |
| Prometheus Stack | kube-prometheus-stack v55 |

---

## CI/CD Pipeline

**File:** `.github/workflows/ci-cd.yml`

```
Push to main
    │
    ├─► Lint (ruff + mypy)
    ├─► Unit tests (pytest)
    ├─► Integration tests (Redis required)
    ├─► Build Docker image → push to GHCR
    └─► Rolling deploy to EKS → smoke test /health
```

Required GitHub secrets:

| Secret | Description |
|--------|-------------|
| `AWS_ACCESS_KEY_ID` | AWS credentials for EKS deploy |
| `AWS_SECRET_ACCESS_KEY` | AWS credentials |
| `OPENAI_API_KEY` | For integration tests |

---

## Performance & Scaling

### Latency targets

| Operation | Target | Mechanism |
|-----------|--------|-----------|
| Cache hit | <5ms | Redis |
| Vector retrieval (p95) | <300ms | HNSW ef=200, 3 replicas |
| End-to-end (p95) | <2s | Streaming + parallel retrieval |
| Ingestion throughput | >1000 docs/min | Kafka + batch embedding (64/req) |

### Concurrency model

```
10,000 concurrent users
  × 1 query / 10s = 1,000 RPS peak

3 pods × 4 uvicorn workers × 50 async connections
  = 600 concurrent streams at baseline

HPA → 50 pods = 10,000 concurrent streams
```

### Cost optimisation tips

- Set `HYBRID_ALPHA=1.0` to skip BM25 on GPU-served models
- Use `text-embedding-3-small` (1536-dim) at ~5× lower cost for high-volume ingestion
- Configure `REDIS_CACHE_TTL=7200` for repeated queries (lectures, FAQs)
- GPU node group starts at 0 — only scales when you deploy a local embedding model

---

## Trade-offs & Alternatives

| Decision | Chosen | Alternative | Trade-off |
|----------|--------|-------------|-----------|
| Vector DB | Weaviate | Pinecone | Weaviate = self-hosted, hybrid built-in; Pinecone = fully managed, extra cost |
| Embedding | OpenAI API | `bge-m3` local | API = easy, cost at scale; local = latency + GPU infra |
| Chunking | Semantic | Fixed-size | Semantic = better coherence; fixed = faster, no API call |
| Reranker | CrossEncoder | Cohere Rerank | CrossEncoder = free, local; Cohere = managed, higher quality |
| Cache key | Content hash | Query string | Hash = language-agnostic; query string = simpler but misses paraphrases |
| Streaming | SSE + WS | Long-poll | SSE = unidirectional stream; WS = bidirectional; long-poll = simpler infra |

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feat/my-feature`)
3. Run tests (`pytest tests/`)
4. Open a Pull Request

---

## License

MIT © 2024 — see [LICENSE](LICENSE) for details.
