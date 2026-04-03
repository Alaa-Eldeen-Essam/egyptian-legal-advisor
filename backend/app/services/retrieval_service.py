from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from fastapi import HTTPException
from sqlalchemy import Select, desc, or_, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.models import Chunk, Document, WebCacheEntry
from app.services.document_service import extract_text_from_payload
from app.services.provider_client import ProviderManager
from app.services.search_manager import SearchManager
from app.utils.legal_branches import legal_branch_label, legal_branch_search_hint, normalize_branch_filter


settings = get_settings()
FILTER_LAW_RE = re.compile(r"(?:القانون|قانون)\s+رقم\s+(\d+)\s+لسنة\s+(\d{4})")
FILTER_ARTICLE_RE = re.compile(r"(?:مادة|المادة)\s*(?:رقم\s*)?(\d+)")
FILTER_COURT_RE = re.compile(r"(محكمة النقض|المحكمة الدستورية العليا|مجلس الدولة)")
FILTER_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
AUTHORITATIVE_QUERY_RE = re.compile(
    r"(?:القانون|قانون|مادة|المادة|لائحة|قرار|مرسوم|دستور|الدستور|"
    r"محكمة|اختصاص|طعن|استئناف|نقض|إجراءات|إجراء|توثيق|تسجيل|قيد|رسوم)"
)
WHITESPACE_RE = re.compile(r"\s+")
INLINE_WHITESPACE_RE = re.compile(r"[^\S\r\n]+")


@dataclass
class SourceEvidence:
    """Evidence returned from local retrieval or official web retrieval.

    Attributes:
        kind: Source origin, either ``document`` or ``web``.
        title: Human-readable source title.
        citation_label: Short label shown beside the citation marker.
        excerpt: Short preview snippet shown in rendered citations and the UI.
        page: Document page number when available.
        article_number: Detected article number when available.
        law_number: Detected law number when available.
        law_year: Detected law year when available.
        court: Court name when the source is case law.
        decision_number: Decision or appeal number when available.
        decision_date: Decision date when available.
        url: Canonical web URL for web sources.
        document_id: Uploaded-document id for local sources.
        score: Retrieval or lexical score when available.
        legal_branch: Classified legal branch for the evidence.
        source_category: Internal source category for web evidence.
        source_category_label: Human-readable category label for the source.
        trust_tier: Lower numbers indicate stronger trust.
        can_support_authoritative_claims: Whether the source may substantively
            support legal conclusions instead of only providing context.
        support_level: Internal support-strength bucket for the evidence.
        support_label: Human-readable Arabic support-strength label.
        display_name: Curated source display name when available.
        grounding_text: Internal evidence body used for prompting and conflict
            detection. For web sources this can contain the full page or a
            deterministic compaction of the full page.
        preview_excerpt: Internal display excerpt retained separately from the
            grounding body for web sources.
        content_scope: Whether the web grounding body reflects the full page
            or a compacted representation of that page.
        content_truncated: Whether the grounding body was compacted or trimmed.
    """

    kind: str
    title: str
    citation_label: str
    excerpt: str
    page: int | None = None
    article_number: str | None = None
    law_number: str | None = None
    law_year: str | None = None
    court: str | None = None
    decision_number: str | None = None
    decision_date: str | None = None
    url: str | None = None
    document_id: int | None = None
    score: float | None = None
    legal_branch: str | None = None
    source_category: str | None = None
    source_category_label: str | None = None
    trust_tier: int | None = None
    can_support_authoritative_claims: bool = True
    support_level: str | None = None
    support_label: str | None = None
    display_name: str | None = None
    grounding_text: str | None = None
    preview_excerpt: str | None = None
    content_scope: str | None = None
    content_truncated: bool = False

    def to_message_citation(self) -> dict:
        """Convert evidence into the persisted message-citation schema.

        Returns:
            dict: Serialized citation payload stored on assistant messages.
        """
        return {
            "kind": self.kind,
            "source_type": self.kind,
            "title": self.title,
            "citation_label": self.citation_label,
            "excerpt": self.preview_excerpt or self.excerpt,
            "page": self.page,
            "article_number": self.article_number,
            "law_number": self.law_number,
            "law_year": self.law_year,
            "court": self.court,
            "decision_number": self.decision_number,
            "decision_date": self.decision_date,
            "url": self.url,
            "source_url": self.url,
            "file_name": self.title if self.kind == "document" else None,
            "document_id": self.document_id,
            "legal_branch": self.legal_branch,
            "source_category": self.source_category,
            "source_category_label": self.source_category_label,
            "trust_tier": self.trust_tier,
            "can_support_authoritative_claims": self.can_support_authoritative_claims,
            "support_level": self.support_level,
            "support_label": self.support_label,
            "display_name": self.display_name,
            "content_scope": self.content_scope,
            "content_truncated": self.content_truncated,
        }


def _extract_filters(query: str) -> dict[str, str | None]:
    """Extract structured legal filters such as article, court, and year."""
    law_match = FILTER_LAW_RE.search(query)
    article_match = FILTER_ARTICLE_RE.search(query)
    court_match = FILTER_COURT_RE.search(query)
    year_match = FILTER_YEAR_RE.search(query)
    return {
        "law_number": law_match.group(1) if law_match else None,
        "law_year": law_match.group(2) if law_match else (year_match.group(1) if year_match else None),
        "article_number": article_match.group(1) if article_match else None,
        "court": court_match.group(1) if court_match else None,
    }


def _query_terms(query: str) -> list[str]:
    """Return normalized query terms used for lightweight lexical scoring."""
    cleaned = re.sub(r"[^\w\u0600-\u06FF]+", " ", query.lower())
    return [term for term in cleaned.split() if len(term) > 2]


def _normalize_extracted_text(text: str) -> str:
    """Normalize extracted source text while preserving coarse line breaks."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    normalized_lines = [INLINE_WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    compacted_lines: list[str] = []
    previous_blank = False
    for line in normalized_lines:
        if not line:
            if compacted_lines and not previous_blank:
                compacted_lines.append("")
            previous_blank = True
            continue
        compacted_lines.append(line)
        previous_blank = False
    return "\n".join(compacted_lines).strip()


def _build_web_hit_terms(query_terms: list[str], filters: dict[str, str | None]) -> list[str]:
    """Return normalized search terms used to locate relevant spans in a page."""
    values: list[str] = list(query_terms)
    values.extend(str(value).strip() for value in filters.values() if value)
    seen: set[str] = set()
    ordered: list[str] = []
    for value in sorted(values, key=len, reverse=True):
        normalized = value.strip().lower()
        if len(normalized) < 2 or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def _find_text_ranges(
    text: str,
    terms: list[str],
    context_chars: int,
    max_matches: int = 12,
) -> list[tuple[int, int]]:
    """Return query-hit ranges inside one text body."""
    if not text or not terms:
        return []
    lowered = text.lower()
    ranges: list[tuple[int, int]] = []
    for term in terms:
        search_from = 0
        while search_from < len(lowered) and len(ranges) < max_matches:
            hit_index = lowered.find(term, search_from)
            if hit_index < 0:
                break
            start = max(0, hit_index - context_chars)
            end = min(len(text), hit_index + len(term) + context_chars)
            ranges.append((start, end))
            search_from = hit_index + len(term)
        if len(ranges) >= max_matches:
            break
    return ranges


def _merge_ranges(ranges: list[tuple[int, int]], gap_tolerance: int = 80) -> list[tuple[int, int]]:
    """Merge overlapping or near-adjacent character ranges."""
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        current = merged[-1]
        if start <= current[1] + gap_tolerance:
            current[1] = max(current[1], end)
            continue
        merged.append([start, end])
    return [(start, end) for start, end in merged]


def _build_preview_excerpt(
    text: str,
    query_terms: list[str],
    filters: dict[str, str | None],
    max_chars: int,
) -> str:
    """Build a short query-aware preview for one source."""
    normalized = _normalize_extracted_text(text)
    if not normalized:
        return ""
    preview_budget = max(int(max_chars), 200)
    hit_ranges = _find_text_ranges(
        normalized,
        _build_web_hit_terms(query_terms, filters),
        max(120, preview_budget // 2),
        max_matches=1,
    )
    if hit_ranges:
        start, end = hit_ranges[0]
        excerpt = normalized[start:end]
    else:
        excerpt = normalized[:preview_budget]
    excerpt = WHITESPACE_RE.sub(" ", excerpt).strip()
    return excerpt[:preview_budget].strip()


def _compact_full_page_text(
    text: str,
    query_terms: list[str],
    filters: dict[str, str | None],
    budget: int,
    hit_context_chars: int,
) -> str:
    """Compact a full page into a deterministic query-aware grounding body."""
    normalized = _normalize_extracted_text(text)
    if not normalized:
        return ""
    max_chars = max(int(budget), 500)
    if len(normalized) <= max_chars:
        return normalized

    separator = "\n...\n"
    hit_ranges = _merge_ranges(
        _find_text_ranges(
            normalized,
            _build_web_hit_terms(query_terms, filters),
            max(int(hit_context_chars), 120),
        )
    )
    selected_ranges: list[tuple[int, int]] = []
    remaining_budget = max_chars

    for start, end in hit_ranges:
        allowance = remaining_budget - (len(separator) if selected_ranges else 0)
        if allowance <= 0:
            break
        span_length = end - start
        if span_length > allowance:
            end = start + allowance
        selected_ranges.append((start, end))
        remaining_budget -= (end - start) + (len(separator) if len(selected_ranges) > 1 else 0)

    optional_ranges: list[tuple[int, int]] = []
    if remaining_budget > 0:
        head_allowance = min(1500, max(remaining_budget // 2, 0))
        tail_allowance = min(1000, max(remaining_budget - head_allowance, 0))
        if head_allowance > 0:
            optional_ranges.append((0, min(head_allowance, len(normalized))))
        if tail_allowance > 0 and len(normalized) > tail_allowance:
            optional_ranges.append((max(0, len(normalized) - tail_allowance), len(normalized)))

    merged_ranges = _merge_ranges(selected_ranges + optional_ranges)
    parts = [normalized[start:end].strip() for start, end in merged_ranges if normalized[start:end].strip()]
    compacted = separator.join(parts).strip()
    if len(compacted) > max_chars:
        compacted = compacted[:max_chars].rstrip()
    return compacted or normalized[:max_chars].rstrip()


def _semantic_similarity(distance: float | None) -> float:
    """Convert a vector distance into a higher-is-better similarity score."""
    if distance is None:
        return 0.0
    safe_distance = max(float(distance), 0.0)
    return 1.0 / (1.0 + safe_distance)


def _local_dedupe_key(source: "SourceEvidence") -> tuple[str, str | None, int | None, str]:
    """Return a stable dedupe key for local evidence candidates."""
    normalized_excerpt = re.sub(r"\s+", " ", source.excerpt or "").strip()[:180]
    return (
        source.title,
        source.article_number,
        source.page,
        normalized_excerpt,
    )


def _build_document_query(filters: dict[str, str | None], legal_branch: str | None) -> Select:
    """Build the chunk query with exact metadata filters where possible."""
    stmt = select(Chunk, Document).join(Document, Chunk.document_id == Document.id)
    normalized_branch = normalize_branch_filter(legal_branch)
    if normalized_branch != "all":
        stmt = stmt.where(Chunk.legal_branch == normalized_branch)
    if filters["law_number"]:
        stmt = stmt.where(
            or_(Chunk.law_number == filters["law_number"], Chunk.text.ilike(f"%{filters['law_number']}%"))
        )
    if filters["law_year"]:
        stmt = stmt.where(or_(Chunk.law_year == filters["law_year"], Chunk.text.ilike(f"%{filters['law_year']}%")))
    if filters["article_number"]:
        stmt = stmt.where(
            or_(Chunk.article_number == filters["article_number"], Chunk.text.ilike(f"%{filters['article_number']}%"))
        )
    if filters["court"]:
        stmt = stmt.where(or_(Chunk.court == filters["court"], Chunk.text.ilike(f"%{filters['court']}%")))
    return stmt


def retrieve_local_sources(
    db: Session,
    query: str,
    provider_manager: ProviderManager,
    legal_branch: str | None = None,
    app_settings: Settings | None = None,
) -> list[SourceEvidence]:
    """Retrieve the strongest matching evidence from uploaded documents.

    Args:
        db: Request-scoped database session.
        query: User query to retrieve evidence for.
        provider_manager: Provider resolver used for embeddings.
        legal_branch: Optional branch filter applied during retrieval.
        app_settings: Optional settings override used mainly in tests.

    Returns:
        list[SourceEvidence]: Retrieved evidence ordered by relevance.
    """
    config = app_settings or settings
    filters = _extract_filters(query)
    query_terms = _query_terms(query)
    _, embedding_provider = provider_manager.get_embedding_provider()
    query_embedding = embedding_provider.embed([query], model_key=None)[0]
    rows = []
    try:
        distance = Chunk.embedding.cosine_distance(query_embedding)
        stmt = (
            _build_document_query(filters, legal_branch)
            .add_columns(distance.label("distance"))
            .order_by(distance)
            .limit(config.local_top_k)
        )
        rows = db.execute(stmt).all()
    except Exception:
        rows = []
    if not rows:
        lexical_terms = query_terms[:4]
        fallback_conditions = [Chunk.text.ilike(f"%{term}%") for term in lexical_terms]
        if not fallback_conditions and query.strip():
            fallback_conditions = [Chunk.text.ilike(f"%{query[:80]}%")]
        fallback_stmt = (
            _build_document_query(filters, legal_branch)
            .where(or_(*fallback_conditions))
            .order_by(desc(Chunk.id))
            .limit(config.local_top_k)
        )
        rows = [(chunk, document, None) for chunk, document in db.execute(fallback_stmt).all()]

    ranked_sources: list[tuple[float, SourceEvidence]] = []
    for chunk, document, score in rows:
        metadata = chunk.metadata_json or {}
        label_bits = [document.title]
        if metadata.get("article_number"):
            label_bits.append(f"مادة {metadata['article_number']}")
        elif chunk.page:
            label_bits.append(f"ص {chunk.page}")
        source = SourceEvidence(
            kind="document",
            title=document.title,
            citation_label=" - ".join(label_bits),
            excerpt=chunk.text[:700].strip(),
            grounding_text=chunk.text.strip(),
            preview_excerpt=chunk.text[:700].strip(),
            page=chunk.page,
            article_number=chunk.article_number,
            law_number=chunk.law_number,
            law_year=chunk.law_year,
            court=chunk.court,
            decision_number=metadata.get("decision_number"),
            decision_date=metadata.get("decision_date"),
            document_id=document.id,
            score=float(score) if score is not None else None,
            legal_branch=chunk.legal_branch or document.legal_branch,
        )
        lexical_score = _score_passage(query_terms, source.excerpt)
        article_boost = 0.35 if source.article_number and filters.get("article_number") == source.article_number else 0.0
        law_boost = 0.25 if source.law_number and filters.get("law_number") == source.law_number else 0.0
        exact_query_boost = 0.6 if query.strip() and query.strip() in source.excerpt else 0.0
        combined_score = (
            lexical_score * 2.0
            + _semantic_similarity(source.score)
            + article_boost
            + law_boost
            + exact_query_boost
        )
        ranked_sources.append((combined_score, source))

    ranked_sources.sort(key=lambda item: item[0], reverse=True)
    deduped_sources: list[SourceEvidence] = []
    seen_keys: set[tuple[str, str | None, int | None, str]] = set()
    for _, source in ranked_sources:
        key = _local_dedupe_key(source)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped_sources.append(source)
        if len(deduped_sources) >= config.local_top_k:
            break
    return deduped_sources


def build_web_search_query(query: str, legal_branch: str | None) -> str:
    """Expand a web search query with the selected legal branch context.

    Args:
        query: Raw user query.
        legal_branch: Requested branch filter.

    Returns:
        str: Branch-aware search query string.
    """
    normalized_branch = normalize_branch_filter(legal_branch)
    if normalized_branch == "all":
        return f"{query} {legal_branch_search_hint('all')}".strip()
    return f"{query} {legal_branch_label(normalized_branch)} {legal_branch_search_hint(normalized_branch)}".strip()


def _is_authoritative_query(query: str) -> bool:
    """Return whether a query asks for a legal rule, text, or official procedure.

    Args:
        query: Raw user question.

    Returns:
        bool: ``True`` when the query should prefer authoritative legal sources.
    """
    return bool(AUTHORITATIVE_QUERY_RE.search(query or ""))


def _score_passage(query_terms: list[str], passage: str) -> float:
    """Compute a simple lexical relevance score for a candidate passage."""
    text = (passage or "").lower()
    matches = sum(1 for term in query_terms if term in text)
    return matches / max(len(query_terms), 1)


def _source_analysis_text(source: SourceEvidence) -> str:
    """Return the text body that should drive web-source analysis."""
    return str(source.grounding_text or source.excerpt or "")


def _score_web_source(
    query: str,
    query_terms: list[str],
    title: str,
    url: str,
    text: str,
) -> float:
    """Compute a whole-page relevance score for a web source."""
    title_score = _score_passage(query_terms, title)
    url_score = _score_passage(query_terms, url)
    body_score = _score_passage(query_terms, text)
    exact_query = query.strip()
    exact_query_boost = 0.75 if exact_query and exact_query in text else 0.0
    title_exact_boost = 0.25 if exact_query and exact_query in title else 0.0
    return (body_score * 2.0) + (title_score * 1.25) + (url_score * 0.35) + exact_query_boost + title_exact_boost


def _is_responsive_web_evidence(
    source: SourceEvidence,
    filters: dict[str, str | None],
) -> bool:
    """Return whether a web source meaningfully responds to the legal query.

    Args:
        source: Candidate web evidence item.
        filters: Structured legal filters extracted from the query.

    Returns:
        bool: ``True`` when the source appears relevant enough to keep.
    """
    if (source.score or 0.0) >= 0.2:
        return True
    grounding_text = _source_analysis_text(source)
    for value in (
        filters.get("law_number"),
        filters.get("law_year"),
        filters.get("article_number"),
        filters.get("court"),
    ):
        if value and value in grounding_text:
            return True
    return (source.score or 0.0) > 0.0 and len(grounding_text.strip()) >= 120


def _rank_web_sources(evidence: list[SourceEvidence]) -> list[SourceEvidence]:
    """Return web evidence ordered by trust tier and passage relevance.

    Args:
        evidence: Raw web evidence candidates.

    Returns:
        list[SourceEvidence]: Ranked web evidence.
    """
    return sorted(
        evidence,
        key=lambda item: (
            item.trust_tier if item.trust_tier is not None else 99,
            -(item.score or 0.0),
            item.title,
        ),
    )


def _finalize_web_grounding(
    evidence: list[SourceEvidence],
    query_terms: list[str],
    filters: dict[str, str | None],
    app_settings: Settings,
) -> list[SourceEvidence]:
    """Apply whole-page grounding budgets to the selected web sources."""
    if not evidence:
        return []

    total_budget = int(app_settings.web_grounding_max_total_chars)
    min_budget_per_source = min(1500, int(app_settings.web_grounding_max_chars_per_source))
    total_web_sources = sum(1 for item in evidence if item.kind == "web")
    seen_web_sources = 0

    for source in evidence:
        if source.kind != "web":
            continue
        seen_web_sources += 1
        full_text = _normalize_extracted_text(source.grounding_text or source.excerpt or "")
        source.preview_excerpt = source.preview_excerpt or source.excerpt
        source.excerpt = source.preview_excerpt or source.excerpt
        if not full_text:
            source.grounding_text = source.excerpt
            source.content_scope = "compacted_full_page"
            source.content_truncated = False
            continue

        remaining_web_sources = total_web_sources - seen_web_sources
        reserved_tail_budget = remaining_web_sources * min_budget_per_source
        available_budget = max(total_budget - reserved_tail_budget, min_budget_per_source)
        per_source_budget = min(int(app_settings.web_grounding_max_chars_per_source), available_budget)
        if total_budget > 0:
            per_source_budget = min(per_source_budget, total_budget)
        per_source_budget = max(per_source_budget, 500)

        if len(full_text) <= per_source_budget:
            source.grounding_text = full_text
            source.content_scope = "full_page"
            source.content_truncated = False
        else:
            source.grounding_text = _compact_full_page_text(
                full_text,
                query_terms,
                filters,
                per_source_budget,
                int(app_settings.web_hit_context_chars),
            )
            source.content_scope = "compacted_full_page"
            source.content_truncated = True

        total_budget = max(total_budget - len(source.grounding_text or ""), 0)

    return evidence


def _select_web_evidence(
    evidence: list[SourceEvidence],
    query: str,
    filters: dict[str, str | None],
    top_k: int,
) -> list[SourceEvidence]:
    """Apply trust-aware ranking while keeping mixed responsive evidence.

    Args:
        evidence: Raw web evidence candidates.
        query: Raw user legal question.
        filters: Structured legal filters extracted from the query.
        top_k: Maximum number of web sources to return.

    Returns:
        list[SourceEvidence]: Ranked responsive web evidence for the answer.
    """
    if not evidence:
        return []

    ranked = _rank_web_sources(evidence)
    responsive = [item for item in ranked if _is_responsive_web_evidence(item, filters)]
    target_count = max(int(top_k), 5)
    if not responsive:
        return ranked[:target_count]

    return responsive[:target_count]


async def _fetch_url_text(
    db: Session,
    url: str,
    title: str,
    provider_manager: ProviderManager,
    app_settings: Settings | None = None,
) -> tuple[str, str]:
    """Fetch, extract, and cache text from an allowlisted legal URL.

    Args:
        db: Request-scoped database session.
        url: Canonical source URL to fetch.
        title: Source title discovered during search.
        provider_manager: Provider resolver used when PDFs require vision.
        app_settings: Optional settings override used mainly in tests.

    Returns:
        tuple[str, str]: Extracted text and resolved title.
    """
    config = app_settings or settings
    now = datetime.now(timezone.utc)
    cached = db.scalar(select(WebCacheEntry).where(WebCacheEntry.url == url))
    if cached and cached.expires_at >= now:
        return cached.extracted_text, cached.title or title

    async with httpx.AsyncClient(timeout=config.search_timeout_seconds, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        payload = response.content

    parsed = urlparse(url)
    if "pdf" in content_type or url.lower().endswith(".pdf"):
        extraction = extract_text_from_payload(
            payload=payload,
            filename=Path(parsed.path or "document.pdf").name or "document.pdf",
            content_type="application/pdf",
            provider_manager=provider_manager,
            app_settings=config,
        )
        text = extraction.text
    else:
        soup = BeautifulSoup(payload, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = _normalize_extracted_text(soup.get_text("\n"))

    text = _normalize_extracted_text(text)

    if not text:
        raise HTTPException(status_code=502, detail=f"Unable to extract content from {url}")

    content_hash = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    if cached is None:
        cached = WebCacheEntry(
            url=url,
            title=title,
            domain=parsed.netloc.lower(),
            extracted_text=text,
            content_hash=content_hash,
            metadata_json={"fetched_via": "web"},
            fetched_at=now,
            expires_at=now + timedelta(hours=config.web_cache_ttl_hours),
        )
        db.add(cached)
    else:
        cached.title = title
        cached.domain = parsed.netloc.lower()
        cached.extracted_text = text
        cached.content_hash = content_hash
        cached.metadata_json = {"fetched_via": "web"}
        cached.fetched_at = now
        cached.expires_at = now + timedelta(hours=config.web_cache_ttl_hours)
    db.commit()
    return text, title


async def retrieve_web_sources(
    db: Session,
    query: str,
    provider_manager: ProviderManager,
    legal_branch: str | None = None,
    app_settings: Settings | None = None,
) -> list[SourceEvidence]:
    """Search official web sources and return the best supporting pages.

    Args:
        db: Request-scoped database session.
        query: User query to search official sources for.
        provider_manager: Provider resolver used when PDFs require vision.
        legal_branch: Optional branch filter applied during retrieval.
        app_settings: Optional settings override used mainly in tests.

    Returns:
        list[SourceEvidence]: Best web-derived evidence pages.
    """
    config = app_settings or settings
    manager = SearchManager(config)
    normalized_branch = normalize_branch_filter(legal_branch)
    filters = _extract_filters(query)
    search_results = await manager.search(build_web_search_query(query, normalized_branch))
    query_terms = _query_terms(query)
    evidence: list[SourceEvidence] = []

    for result in search_results:
        try:
            text, resolved_title = await _fetch_url_text(
                db=db,
                url=result.url,
                title=result.title,
                provider_manager=provider_manager,
                app_settings=config,
            )
        except Exception:
            continue
        full_text = _normalize_extracted_text(text)
        if not full_text:
            continue
        source_entry = manager.get_source_entry(result.url)
        title = resolved_title or result.title or result.url
        citation_label = source_entry.display_name if source_entry else title
        preview_excerpt = _build_preview_excerpt(
            full_text,
            query_terms,
            filters,
            int(config.web_preview_excerpt_chars),
        )
        score = _score_web_source(query, query_terms, title, result.url, full_text)
        evidence.append(
            SourceEvidence(
                kind="web",
                title=title,
                citation_label=citation_label,
                excerpt=preview_excerpt,
                grounding_text=full_text,
                preview_excerpt=preview_excerpt,
                url=result.url,
                score=score,
                legal_branch=normalized_branch if normalized_branch != "all" else "general",
                source_category=source_entry.category if source_entry else None,
                source_category_label=source_entry.category_label if source_entry else None,
                trust_tier=source_entry.trust_tier if source_entry else None,
                can_support_authoritative_claims=(
                    source_entry.can_support_authoritative_claims if source_entry else False
                ),
                support_level=(
                    getattr(source_entry, "support_level", None)
                    or (
                        "authoritative"
                        if source_entry and getattr(source_entry, "trust_tier", None) == 1
                        else "strong_secondary"
                        if source_entry and getattr(source_entry, "trust_tier", None) == 2
                        else "informational"
                        if source_entry and getattr(source_entry, "trust_tier", None) == 3
                        else "reference"
                    )
                ),
                support_label=(
                    getattr(source_entry, "support_label", None)
                    or (
                        "مصدر رسمي معتمد"
                        if source_entry and getattr(source_entry, "trust_tier", None) == 1
                        else "مرجع قانوني ثانوي قوي"
                        if source_entry and getattr(source_entry, "trust_tier", None) == 2
                        else "مرجع معلوماتي غير رسمي"
                        if source_entry and getattr(source_entry, "trust_tier", None) == 3
                        else "مرجع مرجعي"
                    )
                ),
                display_name=source_entry.display_name if source_entry else title,
                content_scope="full_page",
                content_truncated=False,
            )
        )
    selected = _select_web_evidence(evidence, query, filters, config.web_top_k)
    return _finalize_web_grounding(selected, query_terms, filters, config)
