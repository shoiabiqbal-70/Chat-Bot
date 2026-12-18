import asyncio
import json

import httpx
import pytest
from pydantic import SecretStr

from app.services import web_agent


SOURCE = {
    "title": "Example source",
    "url": "https://example.com/source",
    "content": "Example verified information."
}


def tool_call(query, name="web_search"):
    return {
        "id": "call_test",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps({"query": query})
        }
    }


def mock_groq(monkeypatch, calls, status=200):
    monkeypatch.setattr(
        web_agent.settings,
        "groq_api_key",
        SecretStr("test-key")
    )

    original_client = httpx.AsyncClient

    def respond(request):
        payload = json.loads(request.content)

        assert payload["tool_choice"] == "auto"
        assert payload["tools"] == [web_agent.WEB_SEARCH_TOOL]

        return httpx.Response(
            status,
            json={
                "choices": [{
                    "message": {
                        "content": None,
                        "tool_calls": calls
                    }
                }]
            }
        )

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(respond)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(
        web_agent.httpx, "AsyncClient", fake_client
    )


def mock_tavily(monkeypatch):
    queries = []

    async def fake_search(query):
        queries.append(query)
        return [SOURCE]

    monkeypatch.setattr(
        web_agent, "web_search", fake_search
    )

    return queries


def test_no_tool_call(monkeypatch):
    mock_groq(monkeypatch, [])
    queries = mock_tavily(monkeypatch)

    result = asyncio.run(
        web_agent.run_web_agent(
            "How many samples?",
            "The document contains 84 samples."
        )
    )

    assert result["web_search_used"] is False
    assert result["web_sources"] == []
    assert result["web_search_latency_ms"] == 0.0
    assert queries == []


def test_search_tool_execution(monkeypatch):
    mock_groq(monkeypatch, [tool_call("Public information")])
    queries = mock_tavily(monkeypatch)

    result = asyncio.run(
        web_agent.run_web_agent("Test question", "")
    )

    assert result["web_search_used"] is True
    assert result["web_sources"] == [SOURCE]
    assert result["web_search_latency_ms"] >= 0
    assert queries == ["Public information"]


def test_maximum_two_search_calls(monkeypatch):
    mock_groq(monkeypatch, [
        tool_call("Query one"),
        tool_call("Query two"),
        tool_call("Query three")
    ])

    queries = mock_tavily(monkeypatch)

    result = asyncio.run(
        web_agent.run_web_agent("Test question", "")
    )

    assert queries == ["Query one", "Query two"]
    assert len(result["web_sources"]) == 2


def test_empty_query_rejected(monkeypatch):
    mock_groq(monkeypatch, [tool_call("   ")])
    queries = mock_tavily(monkeypatch)

    with pytest.raises(ValueError, match="Empty search query"):
        asyncio.run(
            web_agent.run_web_agent("Test question", "")
        )

    assert queries == []


def test_unknown_tool_not_executed(monkeypatch):
    mock_groq(monkeypatch, [
        tool_call("Test", name="unknown_tool")
    ])

    queries = mock_tavily(monkeypatch)

    result = asyncio.run(
        web_agent.run_web_agent("Test question", "")
    )

    assert result["web_search_used"] is False
    assert queries == []


def test_provider_rate_limit(monkeypatch):
    mock_groq(monkeypatch, [], status=429)
    queries = mock_tavily(monkeypatch)

    with pytest.raises(httpx.HTTPStatusError) as exc:
        asyncio.run(
            web_agent.run_web_agent("Test question", "")
        )

    assert exc.value.response.status_code == 429
    assert queries == []

