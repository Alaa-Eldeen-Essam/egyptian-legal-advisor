from typing import List
import httpx

from .base import SearchProvider, SearchResult
from .utils import _parse_date


class BingSearchProvider(SearchProvider):
    """Bing Web Search adapter."""

    name = "bing"

    def __init__(self, api_key: str, base_url: str):
        """Store Bing credentials and endpoint configuration."""
        self.api_key = api_key
        self.base_url = base_url

    def is_configured(self) -> bool:
        """Return whether the Bing API key is present."""
        return bool(self.api_key)

    async def search(self, query: str, max_results: int, timeout: float) -> List[SearchResult]:
        """Search Bing and normalize the result payload."""
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params = {"q": query, "count": max_results}
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(self.base_url, params=params, headers=headers)
            response.raise_for_status()
            data = response.json()
        results = []
        for item in data.get("webPages", {}).get("value", [])[:max_results]:
            results.append(
                SearchResult(
                    title=item.get("name") or "",
                    url=item.get("url") or "",
                    snippet=item.get("snippet") or "",
                    source=self.name,
                    published_at=_parse_date(item.get("dateLastCrawled")),
                )
            )
        return results
