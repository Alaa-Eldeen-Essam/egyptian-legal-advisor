from app.services.chat_service import (
    _build_grounded_fallback_response,
    _build_insufficient_evidence_answer,
    _build_repair_user_prompt,
    _coerce_answer_to_citation_contract,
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
        "- الاختصاص ينعقد لمحكمة الأسرة في هذه المسألة [1].\n\n"
        "الأساس القانوني\n"
        "- النص المستند إليه يقرر اختصاص محكمة الأسرة بهذه المنازعات [1].\n\n"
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
    assert "uncited_sources_section" in reasons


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
    assert "المصادر\n" in normalized
    assert normalized.count("تنبيه\n") == 1


def test_ensure_legal_sections_rebuilds_exact_section_order() -> None:
    """Canonicalize noisy sections into the exact required order."""
    answer = (
        "الخلاصة\n"
        "* المحكمة المختصة هي محكمة الأسرة [1].\n"
        "---\n"
        "الأساس القانوني\n"
        "* المادة الأولى تقرر الاختصاص [1].\n"
        "المصادر\n"
        "* [1] قانون الأسرة\n"
        "تنبيه\n"
        "هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
    )

    normalized = _ensure_legal_sections(answer)
    assert normalized.startswith("الخلاصة\n- المحكمة المختصة")
    assert "\n\nالأساس القانوني\n" in normalized
    assert "\n\nالمصادر\n" in normalized
    assert normalized.endswith("هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص.")


def test_ensure_legal_sections_drops_repeated_heading_lines_inside_body() -> None:
    """Remove heading echoes that some models insert as list items inside a section."""
    answer = (
        "الخلاصة\n"
        "- الخلاصة [1]\n"
        "- تختص محكمة الأسرة بنظر دعوى النفقة [1].\n\n"
        "الأساس القانوني\n"
        "- الأساس القانوني [1]\n"
        "- المادة الأولى تقرر الاختصاص [1].\n\n"
        "المصادر\n"
        "- [1] قانون الأسرة\n\n"
        "تنبيه\n"
        "هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
    )

    normalized = _ensure_legal_sections(answer)
    assert "- الخلاصة [1]" not in normalized
    assert "- الأساس القانوني [1]" not in normalized
    assert "- تختص محكمة الأسرة بنظر دعوى النفقة [1]." in normalized


def test_build_repair_user_prompt_contains_contract_and_reasons() -> None:
    """Include validation reasons, sources, and the exact contract in repair prompts."""
    citations = [
        {
            "index": 1,
            "citation_marker": "[1]",
            "citation_label": "قانون الأحوال الشخصية",
            "title": "قانون الأحوال الشخصية",
            "excerpt": "تختص محكمة الأسرة بالمنازعات الأسرية.",
            "legal_branch": "family",
            "kind": "document",
        }
    ]

    prompt = _build_repair_user_prompt(
        query="ما المحكمة المختصة؟",
        draft_answer="جواب غير صالح",
        citations=citations,
        legal_branch="family",
        reasons=["uncited_section:الخلاصة"],
    )

    assert "uncited_section:الخلاصة" in prompt
    assert "قانون الأحوال الشخصية" in prompt
    assert "الخلاصة" in prompt
    assert "[1]" in prompt


def test_coerce_answer_to_citation_contract_repairs_uncited_summary_and_sources() -> None:
    """Add missing summary citations and rebuild a canonical sources section."""
    citations = [
        {
            "index": 1,
            "citation_marker": "[1]",
            "citation_label": "family_branch_test - مادة 1",
            "title": "family_branch_test",
            "excerpt": "تختص محكمة الأسرة بنظر دعاوى النفقة الزوجية.",
            "legal_branch": "family",
            "kind": "document",
        },
        {
            "index": 2,
            "citation_marker": "[2]",
            "citation_label": "family_branch_test - مادة 2",
            "title": "family_branch_test",
            "excerpt": "يجوز للزوجة المطالبة بالنفقة عند الامتناع عن الإنفاق.",
            "legal_branch": "family",
            "kind": "document",
        },
    ]
    answer = (
        "الخلاصة\n"
        "- تختص محكمة الأسرة بنظر دعوى النفقة الزوجية.\n"
        "- يجوز للزوجة المطالبة بالنفقة عند الامتناع عن الإنفاق.\n\n"
        "الأساس القانوني\n"
        "- تختص محكمة الأسرة بنظر دعاوى النفقة الزوجية [1].\n"
        "- يجوز للزوجة المطالبة بالنفقة عند الامتناع عن الإنفاق [2].\n\n"
        "المصادر\n"
        "- family_branch_test\n\n"
        "تنبيه\n"
        "هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
    )

    repaired = _coerce_answer_to_citation_contract(answer, citations)
    assert "- تختص محكمة الأسرة بنظر دعوى النفقة الزوجية. [1]" in repaired
    assert "- يجوز للزوجة المطالبة بالنفقة عند الامتناع عن الإنفاق. [2]" in repaired
    assert "- [1] family_branch_test - مادة 1" in repaired
    assert "- [2] family_branch_test - مادة 2" in repaired
