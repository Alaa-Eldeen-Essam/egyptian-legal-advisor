from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys

from bs4 import BeautifulSoup
import httpx


BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


@dataclass
class AllowlistSmokeResult:
    """Structured result for one allowlisted domain fetch."""

    domain: str
    url: str
    status_code: int | None
    ok: bool
    content_type: str | None
    final_url: str | None
    title: str | None
    extracted_text_chars: int
    fetched_at: str
    error: str | None = None


def _canonical_url_for(domain: str) -> str:
    """Return the canonical smoke-test URL for an allowlisted domain."""
    mapping = {
        "register.cc.gov.eg": "https://register.cc.gov.eg/legislations",
        "cc.gov.eg": "https://www.cc.gov.eg/",
        "sccourt.gov.eg": "https://www.sccourt.gov.eg/",
        "emj-eg.com": "https://emj-eg.com/",
        "presidency.eg": "https://www.presidency.eg/",
        "cabinet.gov.eg": "https://www.cabinet.gov.eg/",
        "moj.gov.eg": "https://moj.gov.eg/",
        "aljaridaofficial.gov.eg": "https://aljaridaofficial.gov.eg/",
        "fra.gov.eg": "https://www.fra.gov.eg/",
        "cbe.org.eg": "https://www.cbe.org.eg/",
        "eta.gov.eg": "https://eta.gov.eg/",
        "gafi.gov.eg": "https://www.gafi.gov.eg/",
        "ntra.gov.eg": "https://www.ntra.gov.eg/",
        "edaegypt.gov.eg": "https://edaegypt.gov.eg/",
    }
    return mapping.get(domain, f"https://{domain}/")


def _extract_text_and_title(html: str) -> tuple[str, str | None]:
    """Extract readable text and a best-effort page title from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else None
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text("\n", strip=True)
    return text, title


def _looks_like_block_page(title: str | None, text: str) -> bool:
    """Detect common anti-bot or gateway rejection pages.

    Args:
        title: Extracted page title.
        text: Visible extracted page text.

    Returns:
        bool: ``True`` when the response looks like a block or error page.
    """
    haystack = f"{title or ''}\n{text}".lower()
    block_markers = (
        "request rejected",
        "access denied",
        "forbidden",
        "error 403",
        "captcha",
        "security incident",
    )
    return any(marker in haystack for marker in block_markers)


def main() -> None:
    """Fetch all allowlisted legal domains and print a JSON summary."""
    settings = get_settings()
    results: list[AllowlistSmokeResult] = []
    headers = {"User-Agent": "Mozilla/5.0 (legal-advisor-smoke-test)"}

    for domain in settings.allowed_domains:
        url = _canonical_url_for(domain)
        fetched_at = datetime.now(timezone.utc).isoformat()
        try:
            with httpx.Client(timeout=settings.search_timeout_seconds, follow_redirects=True, headers=headers) as client:
                response = client.get(url)
            content_type = response.headers.get("content-type", "")
            title = None
            extracted_text_chars = 0
            error = None
            if "html" in content_type:
                text, title = _extract_text_and_title(response.text)
                extracted_text_chars = len(text)
                if _looks_like_block_page(title, text):
                    error = "blocked_or_gateway_page"
            result = AllowlistSmokeResult(
                domain=domain,
                url=url,
                status_code=response.status_code,
                ok=response.status_code < 400 and extracted_text_chars >= 50 and error is None,
                content_type=content_type,
                final_url=str(response.url),
                title=title,
                extracted_text_chars=extracted_text_chars,
                fetched_at=fetched_at,
                error=error,
            )
        except Exception as exc:
            result = AllowlistSmokeResult(
                domain=domain,
                url=url,
                status_code=None,
                ok=False,
                content_type=None,
                final_url=None,
                title=None,
                extracted_text_chars=0,
                fetched_at=fetched_at,
                error=str(exc),
            )
        results.append(result)

    import json

    print(
        json.dumps(
            {
                "total_domains": len(results),
                "passed_domains": sum(1 for item in results if item.ok),
                "results": [asdict(item) for item in results],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
