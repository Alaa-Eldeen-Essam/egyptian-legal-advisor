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


@dataclass
class SourceEvidence:
    """Evidence returned from local retrieval or official web retrieval.

    Attributes:
        kind: Source origin, either ``document`` or ``web``.
        title: Human-readable source title.
        citation_label: Short label shown beside the citation marker.
        excerpt: Supporting source excerpt.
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
        display_name: Curated source display name when available.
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
    display_name: str | None = None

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
            "excerpt": self.excerpt,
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
            "display_name": self.display_name,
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
    text = passage.lower()
    matches = sum(1 for term in query_terms if term in text)
    return matches / max(len(query_terms), 1)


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
    excerpt = str(source.excerpt or "")
    for value in (
        filters.get("law_number"),
        filters.get("law_year"),
        filters.get("article_number"),
        filters.get("court"),
    ):
        if value and value in excerpt:
            return True
    return (source.score or 0.0) > 0.0 and len(excerpt.strip()) >= 120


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


def _select_web_evidence(
    evidence: list[SourceEvidence],
    query: str,
    filters: dict[str, str | None],
    top_k: int,
) -> list[SourceEvidence]:
    """Apply trust-tier gating to ranked web evidence.

    Args:
        evidence: Raw web evidence candidates.
        query: Raw user legal question.
        filters: Structured legal filters extracted from the query.
        top_k: Maximum number of web sources to return.

    Returns:
        list[SourceEvidence]: Trust-gated web evidence for the answer.
    """
    if not evidence:
        return []

    ranked = _rank_web_sources(evidence)
    responsive = [item for item in ranked if _is_responsive_web_evidence(item, filters)]
    if not responsive:
        return ranked[:top_k]

    tier_one = [item for item in responsive if item.trust_tier == 1]
    tier_two = [item for item in responsive if item.trust_tier == 2]
    supplementary = [
        item
        for item in responsive
        if item.trust_tier not in {1, 2} or not item.can_support_authoritative_claims
    ]
    if _is_authoritative_query(query) and tier_one:
        return tier_one[:top_k]
    if tier_one:
        return (tier_one + tier_two)[:top_k]
    if tier_two:
        primary = tier_two[:top_k]
        if len(primary) < top_k:
            primary.extend(supplementary[: top_k - len(primary)])
        return primary[:top_k]
    return supplementary[:top_k]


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
        text = WHITESPACE_RE.sub(" ", soup.get_text("\n")).strip()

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
    """Search official web sources and return the best supporting passages.

    Args:
        db: Request-scoped database session.
        query: User query to search official sources for.
        provider_manager: Provider resolver used when PDFs require vision.
        legal_branch: Optional branch filter applied during retrieval.
        app_settings: Optional settings override used mainly in tests.

    Returns:
        list[SourceEvidence]: Best web-derived evidence passages.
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
        passages = [part.strip() for part in re.split(r"\n{2,}", text) if len(part.strip()) > 80]
        if not passages:
            passages = [text[:1500]]
        scored = sorted(
            ((passage, _score_passage(query_terms, passage)) for passage in passages),
            key=lambda item: item[1],
            reverse=True,
        )
        best_passage, score = scored[0]
        source_entry = manager.get_source_entry(result.url)
        title = resolved_title or result.title or result.url
        citation_label = source_entry.display_name if source_entry else title
        evidence.append(
            SourceEvidence(
                kind="web",
                title=title,
                citation_label=citation_label,
                excerpt=best_passage[:900].strip(),
                url=result.url,
                score=score,
                legal_branch=normalized_branch if normalized_branch != "all" else "general",
                source_category=source_entry.category if source_entry else None,
                source_category_label=source_entry.category_label if source_entry else None,
                trust_tier=source_entry.trust_tier if source_entry else None,
                can_support_authoritative_claims=(
                    source_entry.can_support_authoritative_claims if source_entry else False
                ),
                display_name=source_entry.display_name if source_entry else title,
            )
        )
    return _select_web_evidence(evidence, query, filters, config.web_top_k)
