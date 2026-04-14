"""
RAG + ReAct Agent

Hybrid design:
  - Starts with RAG retrieval for grounded answers
  - Falls back to tool-calling (web search, DB lookup, calculator)
    when retrieved context is insufficient
  - Implements the ReAct (Reason + Act) loop with explicit thought steps
  - Supports feedback loop: thumbs up/down updates a quality log
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncGenerator, Callable

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessage

from config.settings import get_settings
from retrieval.retrieval_service import RetrievalService
from generation.llm_service import LLMService, ContextBuilder, CitationExtractor

logger = logging.getLogger(__name__)
settings = get_settings()


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------

class ToolResult(str, Enum):
    SUCCESS = "success"
    ERROR = "error"


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: str = ""
    status: ToolResult = ToolResult.SUCCESS


class ToolRegistry:
    """Register callables as agent tools with OpenAI function-call schema."""

    def __init__(self):
        self._tools: dict[str, tuple[Callable, dict]] = {}

    def register(self, schema: dict):
        def decorator(fn: Callable):
            self._tools[schema["function"]["name"]] = (fn, schema)
            return fn
        return decorator

    async def call(self, name: str, arguments: dict) -> str:
        if name not in self._tools:
            return f"Error: tool '{name}' not found"
        fn, _ = self._tools[name]
        try:
            result = fn(**arguments)
            if asyncio.iscoroutine(result):
                result = await result
            return str(result)
        except Exception as exc:
            logger.error("Tool %s failed: %s", name, exc)
            return f"Error: {exc}"

    @property
    def schemas(self) -> list[dict]:
        return [schema for _, schema in self._tools.values()]


# ---------------------------------------------------------------------------
# Built-in Tools
# ---------------------------------------------------------------------------

def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.register({
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for up-to-date information not in the knowledge base",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"},
                    "num_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    })
    async def web_search(query: str, num_results: int = 5) -> str:
        # Integrate with SerpAPI / Brave Search in production
        return f"[Web search results for '{query}' — integrate SerpAPI here]"

    @registry.register({
        "type": "function",
        "function": {
            "name": "lookup_definition",
            "description": "Look up a technical term or concept definition",
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {"type": "string", "description": "The term to define"},
                },
                "required": ["term"],
            },
        },
    })
    async def lookup_definition(term: str) -> str:
        # Integrate with a dictionary / Wikipedia API
        return f"[Definition lookup for '{term}' — integrate Wikipedia API here]"

    @registry.register({
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A safe math expression, e.g. '2 ** 10 + 5'",
                    }
                },
                "required": ["expression"],
            },
        },
    })
    def calculate(expression: str) -> str:
        import ast
        try:
            # Safe eval: only allow literals and math operators
            tree = ast.parse(expression, mode="eval")
            for node in ast.walk(tree):
                if not isinstance(node, (
                    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
                    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
                    ast.USub, ast.UAdd,
                )):
                    return f"Error: unsafe expression"
            result = eval(compile(tree, "<string>", "eval"))  # noqa: S307 — gated by AST check
            return str(result)
        except Exception as exc:
            return f"Error: {exc}"

    return registry


# ---------------------------------------------------------------------------
# ReAct Agent
# ---------------------------------------------------------------------------

REACT_SYSTEM_PROMPT = """\
You are an expert learning assistant using the ReAct (Reason + Act) framework.

Your approach:
1. THINK: Reason about what the student needs and whether your knowledge base context is sufficient
2. ACT: Use tools when context is missing or for real-time data
3. OBSERVE: Analyze tool results
4. RESPOND: Synthesize a clear, accurate, pedagogically sound answer

Always cite sources. If you're uncertain, say so — never hallucinate.

Context from knowledge base:
{rag_context}
"""

MAX_ITERATIONS = 5


@dataclass
class AgentTrace:
    query: str
    rag_context_used: bool
    tool_calls: list[ToolCall] = field(default_factory=list)
    iterations: int = 0
    final_answer: str = ""
    sources: list[str] = field(default_factory=list)


class ReActAgent:
    """
    ReAct agent that combines RAG retrieval with dynamic tool use.

    Flow:
      1. Retrieve context from vector store
      2. Pass context + tools to LLM
      3. If LLM calls a tool: execute it, append result, loop
      4. When LLM produces a final answer: return it
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        tool_registry: ToolRegistry | None = None,
        client: AsyncOpenAI | None = None,
    ):
        self.retrieval = retrieval_service
        self.tools = tool_registry or build_default_registry()
        self._client = client or AsyncOpenAI(api_key=settings.openai_api_key)
        self.context_builder = ContextBuilder()
        self.citation_extractor = CitationExtractor()

    async def run(
        self,
        query: str,
        session_id: str | None = None,
        conversation_history: list[dict] | None = None,
        filters: dict | None = None,
    ) -> AgentTrace:
        history = conversation_history or []

        # 1. RAG retrieval
        rag_context_obj = await self.retrieval.retrieve(
            query=query,
            conversation_history=history,
            filters=filters,
        )
        rag_context = self.context_builder.build(rag_context_obj.results)
        rag_context_used = bool(rag_context_obj.results)

        trace = AgentTrace(query=query, rag_context_used=rag_context_used)

        # 2. Build initial messages
        messages: list[dict] = [
            {
                "role": "system",
                "content": REACT_SYSTEM_PROMPT.format(rag_context=rag_context),
            },
            *history[-6:],
            {"role": "user", "content": query},
        ]

        # 3. ReAct loop
        for iteration in range(MAX_ITERATIONS):
            trace.iterations = iteration + 1
            response = await self._client.chat.completions.create(
                model=settings.openai_model,
                messages=messages,
                tools=self.tools.schemas,
                tool_choice="auto",
                temperature=settings.temperature,
                max_tokens=settings.max_response_tokens,
            )

            msg: ChatCompletionMessage = response.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))

            # Terminal: no tool calls
            if not msg.tool_calls:
                answer = msg.content or ""
                answer, sources = self.citation_extractor.extract(answer)
                trace.final_answer = answer
                trace.sources = sources
                return trace

            # Execute tool calls
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                result = await self.tools.call(tc.function.name, args)
                tool_call = ToolCall(
                    name=tc.function.name, arguments=args, result=result
                )
                trace.tool_calls.append(tool_call)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        # Fallback: extract last assistant message
        for msg_dict in reversed(messages):
            if msg_dict.get("role") == "assistant" and msg_dict.get("content"):
                trace.final_answer = msg_dict["content"]
                break
        return trace

    async def stream(
        self,
        query: str,
        conversation_history: list[dict] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Streaming variant — tools still run synchronously mid-stream."""
        trace = await self.run(query, conversation_history=conversation_history)
        # Yield the final answer word by word to simulate streaming
        for word in trace.final_answer.split(" "):
            yield word + " "
            await asyncio.sleep(0)  # yield control


# ---------------------------------------------------------------------------
# Feedback Loop
# ---------------------------------------------------------------------------

class FeedbackLogger:
    """
    Store thumbs-up/down feedback for offline RLHF / quality improvement.
    In production: write to a data warehouse or fine-tuning dataset.
    """

    def __init__(self):
        self._log: list[dict] = []

    async def record(
        self,
        session_id: str,
        query: str,
        answer: str,
        rating: int,          # 1 = positive, -1 = negative
        comment: str = "",
    ):
        entry = {
            "session_id": session_id,
            "query": query,
            "answer": answer[:500],
            "rating": rating,
            "comment": comment,
        }
        self._log.append(entry)
        logger.info("Feedback recorded: session=%s rating=%d", session_id, rating)
        # TODO: flush to BigQuery / S3 periodically

    def get_log(self) -> list[dict]:
        return list(self._log)
