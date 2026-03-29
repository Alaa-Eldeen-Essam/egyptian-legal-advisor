from typing import List, Optional
import asyncio
import logging

from .base import SearchProvider, SearchResult

logger = logging.getLogger(__name__)


class XnoxsSearchProvider(SearchProvider):
    """Adapter for the optional local `SearchEngine` package."""

    name = "xnoxs"

    def __init__(self, enabled: bool, engine: Optional[str]):
        """Store the enablement flag and target engine name."""
        self.enabled = enabled
        self.engine = (engine or "brave").lower()

    def is_configured(self) -> bool:
        """Return whether this optional backend is enabled."""
        return bool(self.enabled)

    async def search(self, query: str, max_results: int, timeout: float) -> List[SearchResult]:
        """Search through the local package and normalize the returned results."""
        if not self.enabled:
            return []
        try:
            from SearchEngine import quick_search
        except Exception as exc:
            logger.warning("Xnoxs search import failed: %s", exc)
            return []

        def _run_search():
            """Run the synchronous third-party search call off the event loop."""
            return quick_search(query, engine=self.engine, num_results=max_results)

        try:
            raw_results = await asyncio.to_thread(_run_search)
        except Exception as exc:
            logger.warning("Xnoxs search failed: %s", exc)
            return []

        results: List[SearchResult] = []
        for item in raw_results or []:
            if isinstance(item, dict):
                title = item.get("title") or ""
                url = item.get("url") or ""
                snippet = item.get("snippet") or item.get("description") or ""
            else:
                title = getattr(item, "title", "") or ""
                url = getattr(item, "url", "") or ""
                snippet = (
                    getattr(item, "snippet", None)
                    or getattr(item, "description", None)
                    or ""
                )
            if not url:
                continue
            results.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    source=self.name,
                )
            )
        return results
