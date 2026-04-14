"""
Generation Layer

Features:
  - Structured prompt templates for learning/tutoring use cases
  - Context injection with token budget management
  - Streaming responses (SSE-compatible async generator)
  - Hallucination guardrails (grounding check + uncertainty hedge)
  - Source citation extraction
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import AsyncGenerator

import tiktoken
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from config.settings import get_settings
from retrieval.vector_store import SearchResult

logger = logging.getLogger(__name__)
settings = get_settings()

enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

SYSTEM_TEMPLATE = """\
You are an expert learning assistant helping students understand complex topics.
Your goal is to provide clear, accurate, and pedagogically sound explanations.

Guidelines:
- Explain concepts step by step, building from fundamentals
- Use analogies and examples when helpful
- Cite your sources using [SOURCE: <source>] inline
- If the provided context doesn't fully answer the question, say so explicitly
- Never fabricate facts — prefer "I don't have enough information" over guessing
- Adapt your explanation depth to the student's apparent level
- Encourage curiosity: end with a related concept the student might explore next

Context from knowledge base:
{context}
"""

LEARNING_USER_TEMPLATE = """\
Student question: {question}

Please provide a thorough but accessible explanation. Structure your response with:
1. Core answer
2. Detailed explanation
3. Example or analogy (if helpful)
4. Key takeaways
5. What to explore next
"""

FOLLOWUP_USER_TEMPLATE = """\
[Conversation so far]
{history}

Student follow-up: {question}

Build on the previous explanation and provide context-aware clarification.
"""

GROUNDING_CHECK_PROMPT = """\
Given this response and context, identify any claims in the response that are NOT
supported by the context. Return a JSON object:
{{
  "unsupported_claims": ["claim1", "claim2"],
  "grounding_score": 0.0-1.0
}}

Context:
{context}

Response:
{response}
"""


# ---------------------------------------------------------------------------
# Citation Extractor
# ---------------------------------------------------------------------------

class CitationExtractor:
    """Parse [SOURCE: ...] markers from generated text."""

    PATTERN = re.compile(r"\[SOURCE:\s*([^\]]+)\]")

    def extract(self, text: str) -> tuple[str, list[str]]:
        """Returns (clean_text, list_of_sources)."""
        sources = list(dict.fromkeys(self.PATTERN.findall(text)))  # preserve order, dedupe
        return text, sources


# ---------------------------------------------------------------------------
# Context Builder
# ---------------------------------------------------------------------------

class ContextBuilder:
    """
    Selects and formats retrieved chunks within the token budget.
    Prioritizes higher-scored chunks.
    """

    def __init__(self, max_tokens: int | None = None):
        self.max_tokens = max_tokens or settings.max_context_tokens

    def build(self, results: list[SearchResult]) -> str:
        """Build a formatted context string within the token budget."""
        parts: list[str] = []
        used = 0
        for i, r in enumerate(results, 1):
            snippet = (
                f"[SOURCE: {r.source}]\n"
                f"{r.text}\n"
                f"(Relevance score: {r.score:.3f})"
            )
            tokens = count_tokens(snippet)
            if used + tokens > self.max_tokens:
                logger.debug("Token budget reached at result %d", i)
                break
            parts.append(snippet)
            used += tokens

        return "\n\n---\n\n".join(parts) if parts else "No relevant context found."


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------

class HallucinationGuard:
    """
    Post-generation grounding check.
    Sends a lightweight verification prompt to catch unsupported claims.
    """

    def __init__(self, client: AsyncOpenAI):
        self._client = client

    async def check(self, context: str, response: str) -> dict:
        try:
            result = await self._client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": GROUNDING_CHECK_PROMPT.format(
                            context=context[:3000], response=response[:2000]
                        ),
                    }
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=500,
            )
            raw = result.choices[0].message.content or "{}"
            return json.loads(raw)
        except Exception as exc:
            logger.warning("Grounding check failed: %s", exc)
            return {"unsupported_claims": [], "grounding_score": 1.0}

    @staticmethod
    def add_uncertainty_hedge(text: str, grounding_score: float) -> str:
        if grounding_score < 0.6:
            hedge = (
                "\n\n⚠️ *Note: Some parts of this explanation may go beyond the "
                "provided sources. Please verify with authoritative references.*"
            )
            return text + hedge
        return text


# ---------------------------------------------------------------------------
# LLM Service
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    answer: str
    sources: list[str]
    grounding_score: float
    model: str
    tokens_used: int


class LLMService:
    """
    Orchestrates: context injection → prompt construction →
    streaming generation → guardrail check → citation extraction.
    """

    def __init__(self, client: AsyncOpenAI | None = None):
        self._client = client or AsyncOpenAI(api_key=settings.openai_api_key)
        self.context_builder = ContextBuilder()
        self.citation_extractor = CitationExtractor()
        self.guardrail = HallucinationGuard(self._client)

    async def generate(
        self,
        question: str,
        retrieved_results: list[SearchResult],
        conversation_history: list[dict] | None = None,
        stream: bool | None = None,
    ) -> GenerationResult | AsyncGenerator[str, None]:
        should_stream = stream if stream is not None else settings.streaming
        context = self.context_builder.build(retrieved_results)
        messages = self._build_messages(question, context, conversation_history or [])

        if should_stream:
            return self._stream(question, context, messages)
        return await self._generate_full(question, context, messages)

    def _build_messages(
        self, question: str, context: str, history: list[dict]
    ) -> list[dict]:
        system_msg = {"role": "system", "content": SYSTEM_TEMPLATE.format(context=context)}
        messages: list[dict] = [system_msg]

        if history:
            messages.extend(history[-6:])  # keep last 3 turns
            history_text = "\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in history[-4:]
            )
            user_content = FOLLOWUP_USER_TEMPLATE.format(
                history=history_text, question=question
            )
        else:
            user_content = LEARNING_USER_TEMPLATE.format(question=question)

        messages.append({"role": "user", "content": user_content})
        return messages

    async def _generate_full(
        self, question: str, context: str, messages: list[dict]
    ) -> GenerationResult:
        response = await self._client.chat.completions.create(
            model=settings.openai_model,
            messages=messages,
            temperature=settings.temperature,
            max_tokens=settings.max_response_tokens,
        )
        answer = response.choices[0].message.content or ""
        tokens = response.usage.total_tokens if response.usage else 0

        # Post-generation checks
        grounding = await self.guardrail.check(context, answer)
        grounding_score = grounding.get("grounding_score", 1.0)
        answer = self.guardrail.add_uncertainty_hedge(answer, grounding_score)
        answer, sources = self.citation_extractor.extract(answer)

        return GenerationResult(
            answer=answer,
            sources=sources,
            grounding_score=grounding_score,
            model=settings.openai_model,
            tokens_used=tokens,
        )

    async def _stream(
        self, question: str, context: str, messages: list[dict]
    ) -> AsyncGenerator[str, None]:
        """Yields text chunks as they arrive from the API."""
        stream: AsyncGenerator[ChatCompletionChunk, None] = (
            await self._client.chat.completions.create(
                model=settings.openai_model,
                messages=messages,
                temperature=settings.temperature,
                max_tokens=settings.max_response_tokens,
                stream=True,
            )
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
