from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional


@dataclass
class SearchResult:
    """Normalized search result shared across provider adapters."""

    title: str
    url: str
    snippet: str
    source: str
    published_at: Optional[datetime] = None
    score: Optional[float] = None
    content: Optional[str] = None


@dataclass
class SearchResponse:
    """Structured response envelope for multi-backend search attempts."""

    results: List[SearchResult]
    backend: Optional[str]
    attempted_backends: List[str]
    error: Optional[str] = None


class SearchProvider:
    """Abstract base class implemented by individual search backends."""

    name = "base"

    def is_configured(self) -> bool:
        """Return whether this provider has enough configuration to run."""
        return False

    async def search(self, query: str, max_results: int, timeout: float) -> List[SearchResult]:
        """Search the provider and return normalized results."""
        raise NotImplementedError
