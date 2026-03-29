from typing import List
import httpx

from .base import SearchProvider, SearchResult
from .utils import _parse_date


class TavilySearchProvider(SearchProvider):
    """Tavily search adapter."""

    name = "tavily"

    def __init__(self, api_key: str, base_url: str):
        """Store Tavily credentials and endpoint configuration."""
        self.api_key = api_key
        self.base_url = base_url

    def is_configured(self) -> bool:
        """Return whether the Tavily API key is present."""
        return bool(self.api_key)

    async def search(self, query: str, max_results: int, timeout: float) -> List[SearchResult]:
        """Search Tavily and normalize the result payload."""
        payload = {
            "api_key": self.api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(self.base_url, json=payload)
            response.raise_for_status()
            data = response.json()
        results = []
        for item in data.get("results", [])[:max_results]:
            results.append(
                SearchResult(
                    title=item.get("title") or "",
                    url=item.get("url") or "",
                    snippet=item.get("content") or "",
                    source=self.name,
                    published_at=_parse_date(item.get("published_date")),
                    score=item.get("score"),
                )
            )
        return results
