"""Pydantic request/response models."""
from typing import Any
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    user_id: str | None = None
    filters: dict[str, Any] | None = None
    use_agent: bool = False
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[str]
    retrieval_strategy: str


class IngestRequest(BaseModel):
    sources: list[str] = Field(..., min_length=1)


class FeedbackRequest(BaseModel):
    session_id: str
    query: str
    answer: str
    rating: int = Field(..., ge=-1, le=1)
    comment: str = ""


class HealthResponse(BaseModel):
    status: str
    version: str
