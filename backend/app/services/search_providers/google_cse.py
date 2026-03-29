from typing import List
import httpx

from .base import SearchProvider, SearchResult
from .utils import _parse_date


class GoogleCustomSearchProvider(SearchProvider):
    """Google Custom Search adapter."""

    name = "google"

    def __init__(self, api_key: str, cse_id: str, base_url: str):
        """Store Google Custom Search credentials and endpoint configuration."""
        self.api_key = api_key
        self.cse_id = cse_id
        self.base_url = base_url

    def is_configured(self) -> bool:
        """Return whether the API key and CSE id are configured."""
        return bool(self.api_key and self.cse_id)

    async def search(self, query: str, max_results: int, timeout: float) -> List[SearchResult]:
        """Search Google Custom Search and normalize the result payload."""
        params = {
            "key": self.api_key,
            "cx": self.cse_id,
            "q": query,
            "num": max_results,
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(self.base_url, params=params)
            response.raise_for_status()
            data = response.json()
        results = []
        for item in data.get("items", [])[:max_results]:
            published = (
                item.get("pagemap", {})
                .get("metatags", [{}])[0]
                .get("article:published_time")
            )
            results.append(
                SearchResult(
                    title=item.get("title") or "",
                    url=item.get("link") or "",
                    snippet=item.get("snippet") or "",
                    source=self.name,
                    published_at=_parse_date(published),
                )
            )
        return results
