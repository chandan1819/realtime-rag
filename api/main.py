"""
FastAPI Application — RAG Learning Assistant

Endpoints:
  POST /query          — Standard Q&A (returns full response)
  POST /query/stream   — SSE streaming Q&A
  WS   /ws/{session}  — WebSocket bidirectional chat
  POST /ingest         — Trigger document ingestion
  POST /feedback       — Submit answer quality feedback
  GET  /health         — Health check
  GET  /metrics        — Prometheus metrics
"""
import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

import aiohttp
from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from api.models import (
    QueryRequest,
    QueryResponse,
    IngestRequest,
    FeedbackRequest,
    HealthResponse,
)
from api.middleware.cache import CacheMiddleware
from agents.react_agent import FeedbackLogger, ReActAgent, build_default_registry
from config.settings import get_settings
from embedding.embedding_service import EmbeddingService
from generation.llm_service import LLMService
from ingestion.ingestion_pipeline import IngestionPipeline
from memory.session_manager import Message, SessionManager
from retrieval.retrieval_service import RetrievalService
from retrieval.vector_store import WeaviateVectorStore

logger = logging.getLogger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Application State (shared across requests)
# ---------------------------------------------------------------------------

class AppState:
    ingestion: IngestionPipeline
    embedding: EmbeddingService
    vector_store: WeaviateVectorStore
    retrieval: RetrievalService
    llm: LLMService
    agent: ReActAgent
    session_manager: SessionManager
    feedback_logger: FeedbackLogger
    http_session: aiohttp.ClientSession


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Initializing RAG pipeline components...")
    openai_client = AsyncOpenAI(api_key=settings.openai_api_key)

    state.embedding = EmbeddingService(client=openai_client)
    state.vector_store = WeaviateVectorStore()
    state.retrieval = RetrievalService(
        vector_store=state.vector_store,
        embedding_service=state.embedding,
    )
    state.llm = LLMService(client=openai_client)
    state.agent = ReActAgent(
        retrieval_service=state.retrieval,
        tool_registry=build_default_registry(),
        client=openai_client,
    )
    state.session_manager = SessionManager()
    state.feedback_logger = FeedbackLogger()
    state.ingestion = IngestionPipeline()
    state.http_session = aiohttp.ClientSession()
    await state.ingestion.start()
    logger.info("All components initialized")

    yield

    # Shutdown
    await state.ingestion.stop()
    await state.http_session.close()
    state.vector_store.close()
    logger.info("Shutdown complete")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Production-grade Real-Time RAG Pipeline for Learning",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(CacheMiddleware)


# ---------------------------------------------------------------------------
# Dependency helpers
# ---------------------------------------------------------------------------

def get_state() -> AppState:
    return state


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", version="1.0.0")


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/query", response_model=QueryResponse)
async def query(
    req: QueryRequest,
    app_state: AppState = Depends(get_state),
):
    session_id = req.session_id or str(uuid.uuid4())

    # Load conversation history
    history = await app_state.session_manager.get_history(session_id)

    if req.use_agent:
        trace = await app_state.agent.run(
            query=req.question,
            session_id=session_id,
            conversation_history=history,
            filters=req.filters,
        )
        answer = trace.final_answer
        sources = trace.sources
        strategy = f"agent({trace.iterations} iterations)"
    else:
        context_obj = await app_state.retrieval.retrieve(
            query=req.question,
            conversation_history=history,
            filters=req.filters,
        )
        gen_result = await app_state.llm.generate(
            question=req.question,
            retrieved_results=context_obj.results,
            conversation_history=history,
            stream=False,
        )
        answer = gen_result.answer
        sources = gen_result.sources
        strategy = context_obj.retrieval_strategy

    # Persist messages
    await app_state.session_manager.add_message(
        session_id, Message(role="user", content=req.question)
    )
    await app_state.session_manager.add_message(
        session_id, Message(role="assistant", content=answer)
    )
    if req.user_id:
        await app_state.session_manager.link_session(session_id, req.user_id)
        await app_state.session_manager.record_interaction(req.user_id)

    return QueryResponse(
        session_id=session_id,
        answer=answer,
        sources=sources,
        retrieval_strategy=strategy,
    )


@app.post("/query/stream")
async def query_stream(
    req: QueryRequest,
    app_state: AppState = Depends(get_state),
):
    session_id = req.session_id or str(uuid.uuid4())
    history = await app_state.session_manager.get_history(session_id)
    context_obj = await app_state.retrieval.retrieve(
        query=req.question,
        conversation_history=history,
        filters=req.filters,
    )

    async def event_generator() -> AsyncGenerator[str, None]:
        full_answer = ""
        gen = await app_state.llm.generate(
            question=req.question,
            retrieved_results=context_obj.results,
            conversation_history=history,
            stream=True,
        )
        async for chunk in gen:
            full_answer += chunk
            yield f"data: {json.dumps({'chunk': chunk})}\n\n"

        # Final metadata event
        yield f"data: {json.dumps({'done': True, 'session_id': session_id})}\n\n"

        # Persist async (fire-and-forget)
        asyncio.create_task(
            app_state.session_manager.add_message(
                session_id, Message(role="user", content=req.question)
            )
        )
        asyncio.create_task(
            app_state.session_manager.add_message(
                session_id, Message(role="assistant", content=full_answer)
            )
        )

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.websocket("/ws/{session_id}")
async def websocket_chat(
    websocket: WebSocket,
    session_id: str,
    app_state: AppState = Depends(get_state),
):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            question = data.get("question", "")
            if not question:
                continue

            history = await app_state.session_manager.get_history(session_id)
            context_obj = await app_state.retrieval.retrieve(
                query=question, conversation_history=history
            )

            gen = await app_state.llm.generate(
                question=question,
                retrieved_results=context_obj.results,
                conversation_history=history,
                stream=True,
            )
            full_answer = ""
            async for chunk in gen:
                full_answer += chunk
                await websocket.send_json({"type": "chunk", "content": chunk})

            await websocket.send_json(
                {"type": "done", "session_id": session_id}
            )
            await app_state.session_manager.add_message(
                session_id, Message(role="user", content=question)
            )
            await app_state.session_manager.add_message(
                session_id, Message(role="assistant", content=full_answer)
            )

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: session=%s", session_id)


@app.post("/ingest")
async def ingest(
    req: IngestRequest,
    app_state: AppState = Depends(get_state),
):
    from chunking.semantic_chunker import SemanticChunker
    from embedding.embedding_service import EmbeddingService

    results = {"ingested": [], "skipped": [], "errors": []}

    async def _process_doc(source: str) -> None:
        try:
            if source.startswith("http"):
                doc = await app_state.ingestion.ingest_url(source, app_state.http_session)
            else:
                doc = await app_state.ingestion.ingest_file(source)

            if doc is None:
                results["skipped"].append(source)
                return

            chunker = SemanticChunker(
                embed_fn=lambda texts: asyncio.get_event_loop().run_until_complete(
                    app_state.embedding.embed_texts(texts)
                )
            )
            chunks = chunker.chunk(doc.content, doc.doc_id)

            chunk_embeddings = await app_state.embedding.embed_chunks(chunks)
            chunks_list = [c for c, _ in chunk_embeddings]
            vectors = [e for _, e in chunk_embeddings]

            app_state.vector_store.upsert_chunks(
                chunks_list,
                vectors,
                app_state.embedding.version.version_tag,
            )
            results["ingested"].append(source)

        except Exception as exc:
            logger.error("Ingestion failed for %s: %s", source, exc)
            results["errors"].append({"source": source, "error": str(exc)})

    await asyncio.gather(*[_process_doc(s) for s in req.sources])
    return results


@app.post("/feedback")
async def feedback(
    req: FeedbackRequest,
    app_state: AppState = Depends(get_state),
):
    await app_state.feedback_logger.record(
        session_id=req.session_id,
        query=req.query,
        answer=req.answer,
        rating=req.rating,
        comment=req.comment,
    )
    return {"status": "recorded"}
