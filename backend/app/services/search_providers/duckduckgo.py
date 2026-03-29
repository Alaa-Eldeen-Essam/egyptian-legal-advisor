from typing import List
import html as html_lib
import re
import httpx

from .base import SearchProvider, SearchResult
from .utils import _strip_html


class DuckDuckGoSearchProvider(SearchProvider):
    """DuckDuckGo HTML search adapter used as a final fallback."""

    name = "duckduckgo"

    def __init__(self, base_url: str):
        """Store the DuckDuckGo endpoint base URL."""
        self.base_url = base_url

    def is_configured(self) -> bool:
        """DuckDuckGo HTML search does not require an API key."""
        return True

    async def search(self, query: str, max_results: int, timeout: float) -> List[SearchResult]:
        """Search DuckDuckGo and normalize the returned result cards."""
        params = {"q": query}
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            response = await client.get(self.base_url, params=params)
            response.raise_for_status()
            html = response.text

        results = []
        link_pattern = re.compile(
            r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        snippet_pattern = re.compile(
            r'class="result__snippet[^"]*"[^>]*>(.*?)</',
            re.IGNORECASE | re.DOTALL,
        )

        for match in link_pattern.finditer(html):
            url = html_lib.unescape(match.group(1) or "")
            title = _strip_html(match.group(2) or "")
            snippet_match = snippet_pattern.search(html, match.end(), match.end() + 1200)
            snippet = _strip_html(snippet_match.group(1) if snippet_match else "")
            results.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    source=self.name,
                )
            )
            if len(results) >= max_results:
                break
        return results
