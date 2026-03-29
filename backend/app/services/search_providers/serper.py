from typing import List
import httpx

from .base import SearchProvider, SearchResult
from .utils import _parse_date


class SerperSearchProvider(SearchProvider):
    """Serper adapter for Google-style web search results."""

    name = "serper"

    def __init__(self, api_key: str, base_url: str):
        """Store Serper credentials and endpoint configuration."""
        self.api_key = api_key
        self.base_url = base_url

    def is_configured(self) -> bool:
        """Return whether the Serper API key is present."""
        return bool(self.api_key)

    async def search(self, query: str, max_results: int, timeout: float) -> List[SearchResult]:
        """Search Serper and normalize the organic result payload."""
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {"q": query, "num": max_results}
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(self.base_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        results = []
        for item in data.get("organic", [])[:max_results]:
            results.append(
                SearchResult(
                    title=item.get("title") or "",
                    url=item.get("link") or "",
                    snippet=item.get("snippet") or "",
                    source=self.name,
                    published_at=_parse_date(item.get("date")),
                )
            )
        return results
