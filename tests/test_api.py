"""Integration tests for the FastAPI endpoints."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

from api.main import app
from api.models import QueryResponse


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


class TestHealth:
    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"


class TestQueryEndpoint:
    @patch("api.main.state")
    def test_basic_query(self, mock_state, client):
        mock_state.session_manager.get_history = AsyncMock(return_value=[])
        mock_state.retrieval.retrieve = AsyncMock(
            return_value=MagicMock(results=[], retrieval_strategy="hybrid+mmr+rerank")
        )
        mock_state.llm.generate = AsyncMock(
            return_value=MagicMock(
                answer="Test answer",
                sources=["src/doc1"],
                grounding_score=0.95,
            )
        )
        mock_state.session_manager.add_message = AsyncMock()
        mock_state.session_manager.link_session = AsyncMock()
        mock_state.session_manager.record_interaction = AsyncMock()

        response = client.post(
            "/query",
            json={"question": "What is machine learning?"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "session_id" in data
        assert "sources" in data

    def test_empty_question_rejected(self, client):
        response = client.post("/query", json={"question": ""})
        assert response.status_code == 422

    def test_too_long_question_rejected(self, client):
        response = client.post("/query", json={"question": "x" * 2001})
        assert response.status_code == 422
