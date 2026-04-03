import asyncio
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.services import retrieval_service
from app.services.retrieval_service import (
    SourceEvidence,
    _finalize_web_grounding,
    _is_responsive_web_evidence,
    _query_terms,
    _select_web_evidence,
    retrieve_web_sources,
)
from app.services.search_providers.base import SearchResult


def _web_source(
    title: str,
    *,
    score: float,
    trust_tier: int,
    can_support_authoritative_claims: bool,
    excerpt: str = "المادة 1 تنظم الإجراء القانوني المطلوب.",
    grounding_text: str | None = None,
) -> SourceEvidence:
    """Build a compact web-source fixture for retrieval policy tests."""
    return SourceEvidence(
        kind="web",
        title=title,
        citation_label=title,
        excerpt=excerpt,
        grounding_text=grounding_text or excerpt,
        preview_excerpt=excerpt,
        url=f"https://{title}.test",
        score=score,
        legal_branch="general",
        source_category="test",
        source_category_label="اختبار",
        trust_tier=trust_tier,
        can_support_authoritative_claims=can_support_authoritative_claims,
        display_name=title,
        content_scope="full_page",
        content_truncated=False,
    )


def test_select_web_evidence_keeps_official_results_first_for_authoritative_queries() -> None:
    """Keep tier-1 sources first while still allowing mixed responsive evidence."""
    evidence = [
        _web_source(
            "official",
            score=0.25,
            trust_tier=1,
            can_support_authoritative_claims=True,
        ),
        _web_source(
            "library",
            score=0.95,
            trust_tier=2,
            can_support_authoritative_claims=True,
        ),
        _web_source(
            "consultation",
            score=0.95,
            trust_tier=3,
            can_support_authoritative_claims=False,
        ),
    ]

    selected = _select_web_evidence(
        evidence,
        "ما نص المادة 1 من القانون؟",
        {"law_number": None, "law_year": None, "article_number": "1", "court": None},
        3,
    )

    assert [item.title for item in selected] == ["official", "library", "consultation"]


def test_select_web_evidence_falls_back_to_libraries_before_supplementary_sites() -> None:
    """Use tier-2 libraries first when no official source is responsive."""
    evidence = [
        _web_source(
            "library",
            score=0.65,
            trust_tier=2,
            can_support_authoritative_claims=True,
        ),
        _web_source(
            "consultation",
            score=0.95,
            trust_tier=3,
            can_support_authoritative_claims=False,
        ),
        _web_source(
            "international",
            score=0.85,
            trust_tier=4,
            can_support_authoritative_claims=False,
        ),
    ]

    selected = _select_web_evidence(
        evidence,
        "ما الجهة المختصة بهذه المنازعة؟",
        {"law_number": None, "law_year": None, "article_number": None, "court": None},
        3,
    )

    assert [item.title for item in selected] == ["library", "consultation", "international"]


def test_responsive_web_evidence_uses_full_grounding_text_not_only_preview() -> None:
    """Treat a source as responsive when the answer appears later in the page body."""
    source = _web_source(
        "official",
        score=0.05,
        trust_tier=1,
        can_support_authoritative_claims=True,
        excerpt="مقدمة عامة عن القانون.",
        grounding_text=(
            "مقدمة عامة عن النص القانوني.\n\n"
            "تفاصيل تمهيدية لا تجيب عن السؤال مباشرة.\n\n"
            "المادة 20: تثبت الحضانة للأم ثم لمن يليها وفق الترتيب القانوني."
        ),
    )

    assert _is_responsive_web_evidence(
        source,
        {"law_number": None, "law_year": None, "article_number": "20", "court": None},
    )


def test_finalize_web_grounding_compacts_long_pages_and_preserves_late_hits() -> None:
    """Compact long pages without losing relevant spans near the end of the page."""
    settings = Settings(
        web_grounding_max_chars_per_source=1800,
        web_grounding_max_total_chars=1800,
        web_preview_excerpt_chars=350,
        web_hit_context_chars=120,
    )
    long_page = (
        "مقدمة عامة.\n" * 180
        + "نص إضافي غير حاسم.\n" * 80
        + "وفي ختام الصفحة يثبت النص أن حضانة الأطفال تكون للأم أولاً ما لم يثبت مانع قانوني."
    )
    source = _web_source(
        "official",
        score=0.9,
        trust_tier=1,
        can_support_authoritative_claims=True,
        excerpt="مقدمة عامة.",
        grounding_text=long_page,
    )

    finalized = _finalize_web_grounding(
        [source],
        _query_terms("من يأخذ حضانة الأطفال بعد الطلاق؟"),
        {"law_number": None, "law_year": None, "article_number": None, "court": None},
        settings,
    )

    assert finalized[0].content_scope == "compacted_full_page"
    assert finalized[0].content_truncated is True
    assert "حضانة الأطفال" in (finalized[0].grounding_text or "")
    assert len(finalized[0].grounding_text or "") <= settings.web_grounding_max_chars_per_source


def test_retrieve_web_sources_scores_whole_page_and_surfaces_late_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return a source when the relevant answer appears after a long page introduction."""

    class FakeSearchManager:
        def __init__(self, _settings: Settings) -> None:
            pass

        async def search(self, _query: str) -> list[SearchResult]:
            return [
                SearchResult(
                    title="محكمة الأسرة - مرجع رسمي",
                    url="https://official.test/family",
                    snippet="مرجع رسمي",
                    source="test",
                )
            ]

        def get_source_entry(self, _url: str) -> SimpleNamespace:
            return SimpleNamespace(
                display_name="مرجع رسمي",
                category="official",
                category_label="رسمي",
                trust_tier=1,
                can_support_authoritative_claims=True,
            )

    async def fake_fetch_url_text(**_: object) -> tuple[str, str]:
        return (
            "مقدمة مطولة حول محكمة الأسرة.\n" * 60
            + "وفي نهاية الصفحة يقرر النص أن الحضانة للأم أولاً ما لم يوجد مانع قانوني.",
            "محكمة الأسرة - مرجع رسمي",
        )

    settings = Settings(
        web_grounding_max_chars_per_source=2500,
        web_grounding_max_total_chars=5000,
        web_preview_excerpt_chars=320,
        web_hit_context_chars=120,
    )
    monkeypatch.setattr(retrieval_service, "SearchManager", FakeSearchManager)
    monkeypatch.setattr(retrieval_service, "_fetch_url_text", fake_fetch_url_text)

    sources = asyncio.run(
        retrieve_web_sources(
            db=None,  # type: ignore[arg-type]
            query="مين اللي بياخد حضانة الأطفال بعد الطلاق؟",
            provider_manager=None,  # type: ignore[arg-type]
            legal_branch="family",
            app_settings=settings,
        )
    )

    assert len(sources) == 1
    assert sources[0].title == "محكمة الأسرة - مرجع رسمي"
    assert "الحضانة للأم أولاً" in (sources[0].grounding_text or "")
    assert "الحضانة للأم أولاً" in (sources[0].excerpt or "")
