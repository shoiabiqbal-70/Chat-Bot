import httpx
from app.config import settings


async def web_search(query: str) -> list[dict]:
    """Search the internet using the Tavily API."""

    if not settings.tavily_api_key:
        raise RuntimeError("TAVILY_API_KEY is missing")

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.tavily.com/search",
            headers={
                "Authorization": f"Bearer {settings.tavily_api_key.get_secret_value()}"
            },
            json={
                "query": query,
                "search_depth": "basic",
                "max_results": 5,
                "include_answer": False
            }
        )

        response.raise_for_status()

        return [
            {
                "title": item["title"],
                "url": item["url"],
                "content": item["content"]
            }
            for item in response.json()["results"]
        ]
