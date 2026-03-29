from datetime import datetime, timezone
from typing import Optional
import html as html_lib
import re


def _strip_html(value: str) -> str:
    """Remove HTML markup and collapse whitespace in provider snippets."""
    value = re.sub(r"<[^>]+>", " ", value or "")
    value = html_lib.unescape(value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _parse_date(value: Optional[str]) -> Optional[datetime]:
    """Parse provider date strings into timezone-aware datetimes."""
    if not value:
        return None
    value = value.strip()
    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            parsed = datetime.strptime(value, fmt)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed
        except ValueError:
            continue
    return None
