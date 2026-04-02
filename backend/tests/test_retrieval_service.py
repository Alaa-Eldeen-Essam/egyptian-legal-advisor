from app.services.retrieval_service import SourceEvidence, _select_web_evidence


def _web_source(
    title: str,
    *,
    score: float,
    trust_tier: int,
    can_support_authoritative_claims: bool,
) -> SourceEvidence:
    """Build a compact web-source fixture for retrieval policy tests."""
    return SourceEvidence(
        kind="web",
        title=title,
        citation_label=title,
        excerpt="المادة 1 تنظم الإجراء القانوني المطلوب.",
        url=f"https://{title}.test",
        score=score,
        legal_branch="general",
        source_category="test",
        source_category_label="اختبار",
        trust_tier=trust_tier,
        can_support_authoritative_claims=can_support_authoritative_claims,
        display_name=title,
    )


def test_select_web_evidence_prefers_official_results_for_authoritative_queries() -> None:
    """Keep authoritative legal-text queries anchored to tier-1 sources when available."""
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

    assert [item.title for item in selected] == ["official"]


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
