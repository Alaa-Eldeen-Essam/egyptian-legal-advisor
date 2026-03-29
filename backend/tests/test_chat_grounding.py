from app.services.chat_service import (
    _build_grounded_fallback_response,
    _build_insufficient_evidence_answer,
    _ensure_legal_sections,
    _validate_grounded_answer,
)


def test_validate_grounded_answer_accepts_cited_structured_response() -> None:
    """Accept answers that cite the provided sources in the required sections."""
    citations = [
        {
            "index": 1,
            "kind": "document",
            "citation_marker": "[1]",
            "citation_label": "قانون الأحوال الشخصية",
            "excerpt": "تختص محكمة الأسرة بالمنازعات الأسرية.",
            "legal_branch": "family",
        }
    ]
    answer = (
        "الخلاصة\n"
        "الاختصاص ينعقد لمحكمة الأسرة في هذه المسألة [1].\n\n"
        "الأساس القانوني\n"
        "النص المستند إليه يقرر اختصاص محكمة الأسرة بهذه المنازعات [1].\n\n"
        "المصادر\n"
        "- [1] قانون الأحوال الشخصية\n\n"
        "تنبيه\n"
        "هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
    )

    is_valid, reasons = _validate_grounded_answer(answer, citations, "family")
    assert is_valid is True
    assert reasons == []


def test_validate_grounded_answer_rejects_missing_citations() -> None:
    """Reject answers that omit citation markers in substantive sections."""
    citations = [
        {
            "index": 1,
            "kind": "document",
            "citation_marker": "[1]",
            "citation_label": "قانون مدني",
            "excerpt": "يلتزم المدين بتنفيذ التزامه.",
            "legal_branch": "civil",
        }
    ]
    answer = (
        "الخلاصة\n"
        "هذه إجابة عامة بلا استشهاد.\n\n"
        "الأساس القانوني\n"
        "هذا القسم أيضاً بلا استشهاد.\n\n"
        "المصادر\n"
        "- قانون مدني\n\n"
        "تنبيه\n"
        "هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
    )

    is_valid, reasons = _validate_grounded_answer(answer, citations, "civil")
    assert is_valid is False
    assert "missing_citations" in reasons
    assert "uncited_section:الخلاصة" in reasons
    assert "uncited_section:الأساس القانوني" in reasons


def test_build_grounded_fallback_response_uses_available_citations() -> None:
    """Build a deterministic fallback that still preserves citations and sections."""
    citations = [
        {
            "index": 1,
            "citation_marker": "[1]",
            "citation_label": "قانون العمل",
            "title": "قانون العمل",
            "excerpt": "ينظم قانون العمل حقوق العامل وصاحب العمل.",
            "source_url": "https://example.test/labor",
            "legal_branch": "labor",
            "kind": "document",
        }
    ]

    response = _build_grounded_fallback_response(
        "ما هي حقوق العامل؟",
        citations,
        "labor",
        ["missing_citations"],
    )

    assert "الخلاصة" in response
    assert "الأساس القانوني" in response
    assert "المصادر" in response
    assert "تنبيه" in response
    assert "[1]" in response


def test_build_insufficient_evidence_answer_mentions_selected_branch() -> None:
    """Mention the requested branch in the insufficient-evidence refusal."""
    response = _build_insufficient_evidence_answer("constitutional")
    assert "دستوري" in response


def test_ensure_legal_sections_normalizes_markdown_headings() -> None:
    """Normalize markdown-styled headings without duplicating the disclaimer."""
    answer = (
        "**الخلاصة:** المحكمة المختصة هي محكمة الأسرة [1].\n\n"
        "**الأساس القانوني:** النص يقرر اختصاص محكمة الأسرة [1].\n\n"
        "**المصادر:** [1] مستند الأسرة\n\n"
        "**تنبيه:** هذا الرد معلوماتي ولا يغني عن استشارة محام مرخص."
    )

    normalized = _ensure_legal_sections(answer)
    assert "الخلاصة\n" in normalized
    assert "الأساس القانوني\n" in normalized
    assert normalized.count("تنبيه\n") == 1
