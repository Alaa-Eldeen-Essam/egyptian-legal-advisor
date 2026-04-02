from __future__ import annotations

from datetime import datetime, timezone
import html as html_lib
import json
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from app.services.legal_source_catalog import (
    LegalSourceCatalogEntry,
    build_active_source_catalog,
    load_default_legal_source_catalog,
)
from app.services.search_providers.base import SearchResult


def _parse_backend_order(raw: str | None) -> list[str]:
    """Parse the configured search backend order into a normalized list."""
    if not raw:
        return ["serper", "bing", "duckduckgo"]
    parts = [part.strip().lower() for part in raw.replace(",", "|").split("|")]
    order = [part for part in parts if part]
    return order or ["serper", "bing", "duckduckgo"]


def _normalize_domains(values: Any) -> list[str]:
    """Normalize configured domain allowlists into lowercase hostnames."""
    if values is None:
        return []
    if isinstance(values, str):
        raw_items = values.replace("|", ",").split(",")
        return [item.strip().lower() for item in raw_items if item.strip()]
    if isinstance(values, (list, tuple, set)):
        return [str(item).strip().lower() for item in values if str(item).strip()]
    return []


def _host_matches(domain: str, allowed_domain: str) -> bool:
    """Return whether a result host matches an allowlisted domain or subdomain."""
    return domain == allowed_domain or domain.endswith(f".{allowed_domain}")


def _matching_allowed_entry(domain: str, catalog_entries: list[LegalSourceCatalogEntry]) -> LegalSourceCatalogEntry | None:
    """Return the matching allowlisted catalog entry for a host when one exists.

    Args:
        domain: Host extracted from a search result URL.
        catalog_entries: Ordered curated source entries.

    Returns:
        LegalSourceCatalogEntry | None: Matching source entry, if any.
    """
    for entry in catalog_entries:
        if _host_matches(domain, entry.domain):
            return entry
    return None


def _strip_html(value: str) -> str:
    """Remove HTML tags and collapse whitespace in text snippets."""
    value = re.sub(r"<[^>]+>", " ", value or "")
    value = html_lib.unescape(value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _parse_date(value: str | None) -> datetime | None:
    """Parse dates returned by search providers into timezone-aware datetimes."""
    if not value:
        return None
    raw = value.strip()
    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            parsed = datetime.strptime(raw, fmt)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed
        except ValueError:
            continue
    return None


def _request_json(url: str, *, headers: dict[str, str] | None = None, body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Perform a simple JSON HTTP request using the standard library."""
    request = Request(
        url,
        data=None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST" if body is not None else "GET",
    )
    try:
        with urlopen(request, timeout=20.0) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore") if exc.fp else ""
        raise RuntimeError(f"search request failed with HTTP {exc.code}: {detail or exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(f"search request failed: {exc.reason}") from exc
    return json.loads(raw or "{}")


def _request_text(url: str, *, headers: dict[str, str] | None = None) -> str:
    """Perform a simple text HTTP GET request using the standard library."""
    request = Request(url, headers=headers or {}, method="GET")
    try:
        with urlopen(request, timeout=20.0) as response:
            return response.read().decode("utf-8", errors="ignore")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore") if exc.fp else ""
        raise RuntimeError(f"search request failed with HTTP {exc.code}: {detail or exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(f"search request failed: {exc.reason}") from exc


class SearchManager:
    """Search trusted legal websites using a backend fallback chain."""

    def __init__(self, settings: Any) -> None:
        """Initialize the search manager from application settings.

        Args:
            settings: Loaded application settings object.
        """
        self.settings = settings
        configured_domains = _normalize_domains(
            getattr(settings, "allowed_domains", None)
            or getattr(settings, "legal_web_allowed_domains", None)
        )
        base_catalog = load_default_legal_source_catalog()
        self.source_catalog = list(build_active_source_catalog(base_catalog, configured_domains))
        self.allowed_domains = [entry.domain for entry in self.source_catalog]
        self.backend_order = _parse_backend_order(getattr(settings, "search_backends", None))
        self.search_timeout_seconds = float(getattr(settings, "search_timeout_seconds", 20.0))
        self.search_max_results = int(getattr(settings, "search_max_results", 5))
        self.serper_api_key = getattr(settings, "serper_api_key", "") or ""
        self.serper_api_url = getattr(settings, "serper_api_url", "https://google.serper.dev/search")
        self.bing_api_key = getattr(settings, "bing_api_key", "") or ""
        self.bing_api_url = getattr(settings, "bing_api_url", "https://api.bing.microsoft.com/v7.0/search")
        self.duckduckgo_api_url = getattr(settings, "duckduckgo_api_url", "https://html.duckduckgo.com/html/")

    def _allowed_result(self, result: SearchResult) -> bool:
        """Return whether a search result is inside the allowlisted domains.

        Args:
            result: Normalized search result candidate.

        Returns:
            bool: ``True`` when the result hostname is allowlisted.
        """
        domain = urlparse(result.url or "").netloc.lower()
        if not domain:
            return False
        return _matching_allowed_entry(domain, self.source_catalog) is not None

    def get_source_entry(self, url: str) -> LegalSourceCatalogEntry | None:
        """Return curated catalog metadata for a result URL.

        Args:
            url: Result URL whose hostname should be matched.

        Returns:
            LegalSourceCatalogEntry | None: Matching source-catalog entry.
        """
        domain = urlparse(url or "").netloc.lower()
        return _matching_allowed_entry(domain, self.source_catalog)

    def _filter_results(self, results: list[SearchResult]) -> list[SearchResult]:
        """Filter out disallowed domains and duplicate URLs.

        Args:
            results: Raw normalized results from a search backend.

        Returns:
            list[SearchResult]: Filtered result set ready for retrieval.
        """
        seen_urls: set[str] = set()
        filtered: list[SearchResult] = []
        for result in results:
            if not self._allowed_result(result):
                continue
            url = (result.url or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            filtered.append(result)
        ranked = sorted(
            enumerate(filtered),
            key=lambda item: (
                self._result_priority(item[1].url or ""),
                item[0],
            ),
        )
        return [item for _, item in ranked]

    def _result_priority(self, url: str) -> tuple[int, int]:
        """Return the trust-aware ranking priority for a result URL.

        Args:
            url: Result URL whose hostname should be ranked.

        Returns:
            tuple[int, int]: Lower values indicate higher trust and earlier
            curated ordering.
        """
        entry = self.get_source_entry(url)
        if entry is None:
            return (99, 99)
        return (entry.trust_tier, entry.order)

    def _search_serper(self, query: str) -> list[SearchResult]:
        """Search via Serper when an API key is configured.

        Args:
            query: User search query.

        Returns:
            list[SearchResult]: Normalized results from Serper.
        """
        if not self.serper_api_key:
            return []
        data = _request_json(
            self.serper_api_url,
            headers={"X-API-KEY": self.serper_api_key},
            body={"q": query, "num": self.search_max_results},
        )
        results: list[SearchResult] = []
        for item in data.get("organic", [])[: self.search_max_results]:
            results.append(
                SearchResult(
                    title=item.get("title") or "",
                    url=item.get("link") or "",
                    snippet=item.get("snippet") or "",
                    source="serper",
                    published_at=_parse_date(item.get("date")),
                )
            )
        return results

    def _search_bing(self, query: str) -> list[SearchResult]:
        """Search via Bing when an API key is configured.

        Args:
            query: User search query.

        Returns:
            list[SearchResult]: Normalized results from Bing.
        """
        if not self.bing_api_key:
            return []
        url = f"{self.bing_api_url}?{urlencode({'q': query, 'count': self.search_max_results})}"
        data = _request_json(url, headers={"Ocp-Apim-Subscription-Key": self.bing_api_key})
        results: list[SearchResult] = []
        for item in data.get("webPages", {}).get("value", [])[: self.search_max_results]:
            results.append(
                SearchResult(
                    title=item.get("name") or "",
                    url=item.get("url") or "",
                    snippet=item.get("snippet") or "",
                    source="bing",
                    published_at=_parse_date(item.get("dateLastCrawled")),
                )
            )
        return results

    def _search_duckduckgo(self, query: str) -> list[SearchResult]:
        """Search DuckDuckGo HTML results as the last discovery fallback.

        Args:
            query: User search query.

        Returns:
            list[SearchResult]: Normalized results from DuckDuckGo.
        """
        html = _request_text(
            f"{self.duckduckgo_api_url}?{urlencode({'q': query})}",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        results: list[SearchResult] = []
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
                    source="duckduckgo",
                )
            )
            if len(results) >= self.search_max_results:
                break
        return results

    async def search(self, query: str) -> list[SearchResult]:
        """Search backends in order and return the first filtered result set.

        Args:
            query: User search query.

        Returns:
            list[SearchResult]: Filtered results from the first backend that
            yields allowlisted matches.
        """
        query = (query or "").strip()
        if not query:
            return []

        searchers = {
            "serper": self._search_serper,
            "bing": self._search_bing,
            "duckduckgo": self._search_duckduckgo,
        }

        for backend_name in self.backend_order:
            searcher = searchers.get(backend_name)
            if searcher is None:
                continue
            results = searcher(query)
            filtered = self._filter_results(results)
            if filtered:
                return filtered

        return []
