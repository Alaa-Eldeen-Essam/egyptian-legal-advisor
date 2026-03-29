from typing import List
import httpx

from .base import SearchProvider, SearchResult
from .utils import _parse_date


class BraveSearchProvider(SearchProvider):
    """Brave Search API adapter."""

    name = "brave"

    def __init__(self, api_key: str, base_url: str):
        """Store Brave credentials and endpoint configuration."""
        self.api_key = api_key
        self.base_url = base_url

    def is_configured(self) -> bool:
        """Return whether the Brave API key is present."""
        return bool(self.api_key)

    async def search(self, query: str, max_results: int, timeout: float) -> List[SearchResult]:
        """Search Brave and normalize the result payload."""
        headers = {"X-Subscription-Token": self.api_key}
        params = {"q": query, "count": max_results}
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(self.base_url, params=params, headers=headers)
            response.raise_for_status()
            data = response.json()
        results = []
        web = data.get("web", {})
        for item in web.get("results", [])[:max_results]:
            results.append(
                SearchResult(
                    title=item.get("title") or "",
                    url=item.get("url") or "",
                    snippet=item.get("description") or "",
                    source=self.name,
                    published_at=_parse_date(item.get("page_age")),
                )
            )
        return results
