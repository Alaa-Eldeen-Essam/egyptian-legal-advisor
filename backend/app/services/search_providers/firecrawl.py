from typing import List
import httpx

from .base import SearchProvider, SearchResult
from .utils import _parse_date


class FirecrawlSearchProvider(SearchProvider):
    """Firecrawl search adapter."""

    name = "firecrawl"

    def __init__(self, api_key: str, base_url: str):
        """Store Firecrawl credentials and endpoint configuration."""
        self.api_key = api_key
        self.base_url = base_url

    def is_configured(self) -> bool:
        """Return whether the Firecrawl API key is present."""
        return bool(self.api_key)

    async def search(self, query: str, max_results: int, timeout: float) -> List[SearchResult]:
        """Search Firecrawl and normalize the result payload."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "query": query,
            "limit": max_results,
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(self.base_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        results = []
        items = data.get("data") or data.get("results") or []
        for item in items[:max_results]:
            results.append(
                SearchResult(
                    title=item.get("title") or item.get("metadata", {}).get("title") or "",
                    url=item.get("url") or item.get("metadata", {}).get("url") or "",
                    snippet=item.get("snippet") or item.get("content") or item.get("text") or "",
                    source=self.name,
                    published_at=_parse_date(item.get("published_at") or item.get("metadata", {}).get("published_at")),
                )
            )
        return results
