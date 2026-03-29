from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str
    published_at: Optional[datetime] = None
    score: Optional[float] = None
    content: Optional[str] = None


@dataclass
class SearchResponse:
    results: List[SearchResult]
    backend: Optional[str]
    attempted_backends: List[str]
    error: Optional[str] = None


class SearchProvider:
    name = "base"

    def is_configured(self) -> bool:
        return False

    async def search(self, query: str, max_results: int, timeout: float) -> List[SearchResult]:
        raise NotImplementedError
