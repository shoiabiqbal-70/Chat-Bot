import asyncio
import json

import httpx
import pytest
from pydantic import SecretStr

from app.services import answer_service


SOURCE = {
    "title": "Example research source",
    "url": "https://example.com/research",
    "content": "The research project collected 84 samples."
}


def mock_agent(monkeypatch, used, sources):
    async def fake_agent(question, document_context):
        return {
            "web_search_used": used,
            "web_sources": sources,
            "web_search_latency_ms": 120.0 if used else 0.0
        }

    monkeypatch.setattr(
        answer_service, "run_web_agent", fake_agent
    )


def mock_generation(monkeypatch, answer, citations):
    monkeypatch.setattr(
        answer_service.settings,
        "groq_api_key",
        SecretStr("test-key")
    )

    original_client = httpx.AsyncClient

    def respond(request):
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "answer": answer,
                            "abstained": False,
                            "citations": citations
                        })
                    }
                }]
            }
        )

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(respond)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(
        answer_service.httpx, "AsyncClient", fake_client
    )


def test_agent_declines_web_search(monkeypatch):
    mock_agent(monkeypatch, False, [])

    result = asyncio.run(
        answer_service._web_fallback("Test question", [])
    )

    assert result is None


def test_empty_web_results_abstain(monkeypatch):
    mock_agent(monkeypatch, True, [])

    result = asyncio.run(
        answer_service._web_fallback("Test question", [])
    )

    assert result.abstained is True
    assert result.web_search_used is True
    assert result.source_type == "none"


def test_web_answer_valid_citation(monkeypatch):
    mock_agent(monkeypatch, True, [SOURCE])
    mock_generation(monkeypatch, "84 samples", [SOURCE["url"]])

    result = asyncio.run(
        answer_service._web_fallback("How many samples?", [])
    )

    assert result.abstained is False
    assert result.source_type == "web"
    assert result.web_search_used is True
    assert result.web_citations == [SOURCE["url"]]
    assert result.citations == []
    assert result.answer == "84 samples"


def test_invalid_web_citation_rejected(monkeypatch):
    mock_agent(monkeypatch, True, [SOURCE])
    mock_generation(
        monkeypatch,
        "84 samples",
        ["https://example.com/invented-source"]
    )

    with pytest.raises(answer_service.AnswerError):
        asyncio.run(
            answer_service._web_fallback("How many samples?", [])
        )


def test_missing_web_citation_abstains(monkeypatch):
    mock_agent(monkeypatch, True, [SOURCE])
    mock_generation(monkeypatch, "84 samples", [])

    result = asyncio.run(
        answer_service._web_fallback("How many samples?", [])
    )

    assert result.abstained is True
    assert result.source_type == "none"

