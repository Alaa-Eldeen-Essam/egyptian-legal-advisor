from app.services.chat_service import (
    _attempt_structured_generation,
    _build_sources_block,
    _build_conflict_response,
    _build_grounded_fallback_response,
    _build_insufficient_evidence_answer,
    _build_repair_user_prompt,
    _build_supplementary_only_answer,
    _build_signal_conflict_response,
    _coerce_answer_to_citation_contract,
    _detect_authority_conflicts,
    _detect_source_conflicts,
    _ensure_legal_sections,
    _extract_json_payload,
    _salvage_unsectioned_answer,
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
        "درجة الثقة\n"
        "- عالية (رسمي): النتيجة مستندة إلى مستند مرفوع ومتسق [1].\n\n"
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


def test_build_sources_block_uses_internal_grounding_text_for_prompt_context() -> None:
    """Include the full grounding body in prompts, not only the preview excerpt."""
    citations = [
        {
            "index": 1,
            "kind": "web",
            "citation_marker": "[1]",
            "citation_label": "مرجع رسمي",
            "title": "مرجع رسمي",
            "excerpt": "معاينة قصيرة لا تكفي وحدها.",
            "grounding_text": "مقدمة عامة.\n\nوفي نهاية الصفحة يثبت النص أن الحضانة للأم أولاً ما لم يوجد مانع قانوني.",
            "legal_branch": "family",
            "trust_tier": 1,
            "can_support_authoritative_claims": True,
            "content_scope": "full_page",
        }
    ]

    block = _build_sources_block(citations)

    assert "وفي نهاية الصفحة يثبت النص" in block
    assert "معاينة قصيرة لا تكفي وحدها." not in block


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


def test_validate_grounded_answer_rejects_overstated_confidence_for_supplementary_only_support() -> None:
    """Reject answers that overstate certainty when support is supplementary only."""
    citations = [
        {
            "index": 1,
            "kind": "web",
            "citation_marker": "[1]",
            "citation_label": "محامي دوت كوم",
            "excerpt": "تقدم هذه الصفحة شرحاً عاماً للمسألة القانونية.",
            "legal_branch": "civil",
            "trust_tier": 3,
            "can_support_authoritative_claims": False,
        }
    ]
    answer = (
        "الخلاصة\n"
        "- الحكم القانوني النهائي هو كذا [1].\n\n"
        "درجة الثقة\n"
        "- عالية (رسمي): هذه نتيجة قطعية ونهائية.\n\n"
        "الأساس القانوني\n"
        "- يستند هذا الجزم إلى المصدر المذكور [1].\n\n"
        "المصادر\n"
        "- [1] محامي دوت كوم - مرجع معلوماتي غير رسمي\n\n"
        "تنبيه\n"
        "هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
    )

    is_valid, reasons = _validate_grounded_answer(answer, citations, "civil")

    assert is_valid is False
    assert "overstated_confidence" in reasons


def test_build_supplementary_only_answer_surfaces_non_authoritative_status() -> None:
    """Return a cautious informative answer when only supplementary web references were found."""
    citations = [
        {
            "index": 1,
            "kind": "web",
            "citation_marker": "[1]",
            "citation_label": "محامي دوت كوم",
            "title": "محامي دوت كوم",
            "excerpt": "شرح عام للمسألة القانونية.",
            "legal_branch": "family",
            "trust_tier": 3,
            "can_support_authoritative_claims": False,
        }
    ]

    response = _build_supplementary_only_answer(
        "ما الحكم القانوني؟",
        "family",
        citations,
    )

    assert "الخلاصة" in response
    assert "درجة الثقة" in response
    assert "مرجع معلوماتي غير رسمي" in response
    assert "إفادة أولية" in response or "غير نهائية" in response
    assert "[1]" in response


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
    assert "درجة الثقة" in response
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


def test_detect_authority_conflicts_flags_opposite_excerpts_for_same_article() -> None:
    """Detect direct conflicts when the same article carries opposite directives."""
    citations = [
        {
            "index": 1,
            "citation_marker": "[1]",
            "citation_label": "القانون رقم 1 لسنة 2000 - مادة 6",
            "law_number": "1",
            "law_year": "2000",
            "article_number": "6",
            "excerpt": "يجوز للزوجة رفع الدعوى أمام محكمة الأسرة.",
        },
        {
            "index": 2,
            "citation_marker": "[2]",
            "citation_label": "القانون رقم 1 لسنة 2000 - مادة 6",
            "law_number": "1",
            "law_year": "2000",
            "article_number": "6",
            "excerpt": "لا يجوز رفع الدعوى أمام محكمة الأسرة في هذه الحالة.",
        },
    ]

    conflicts = _detect_authority_conflicts(citations)

    assert len(conflicts) == 1
    assert conflicts[0]["markers"] == ["[1]", "[2]"]
    assert "excerpt_polarity_conflict" in conflicts[0]["reasons"]


def test_detect_authority_conflicts_uses_grounding_text_beyond_preview_excerpt() -> None:
    """Read the full internal grounding body when preview excerpts are neutral."""
    citations = [
        {
            "index": 1,
            "citation_marker": "[1]",
            "citation_label": "القانون رقم 1 لسنة 2000 - مادة 20",
            "law_number": "1",
            "law_year": "2000",
            "article_number": "20",
            "excerpt": "معاينة عامة.",
            "grounding_text": "مقدمة.\n\nيجوز للأب طلب الحضانة في هذه الحالة.",
        },
        {
            "index": 2,
            "citation_marker": "[2]",
            "citation_label": "القانون رقم 1 لسنة 2000 - مادة 20",
            "law_number": "1",
            "law_year": "2000",
            "article_number": "20",
            "excerpt": "معاينة عامة.",
            "grounding_text": "مقدمة.\n\nلا يجوز للأب طلب الحضانة في هذه الحالة.",
        },
    ]

    conflicts = _detect_authority_conflicts(citations)

    assert len(conflicts) == 1
    assert "excerpt_polarity_conflict" in conflicts[0]["reasons"]


def test_build_conflict_response_surfaces_conflict_in_required_sections() -> None:
    """Build a deterministic conflict answer instead of a definitive synthesis."""
    citations = [
        {
            "index": 1,
            "citation_marker": "[1]",
            "citation_label": "القانون رقم 10 لسنة 2004 - مادة 1",
            "law_number": "10",
            "law_year": "2004",
            "article_number": "1",
            "excerpt": "يجوز رفع الدعوى أمام محكمة الأسرة.",
        },
        {
            "index": 2,
            "citation_marker": "[2]",
            "citation_label": "القانون رقم 10 لسنة 2006 - مادة 1",
            "law_number": "10",
            "law_year": "2006",
            "article_number": "1",
            "excerpt": "لا يجوز رفع الدعوى أمام محكمة الأسرة.",
        },
    ]
    conflicts = _detect_authority_conflicts(citations)

    response = _build_conflict_response(
        query="ما المحكمة المختصة؟",
        legal_branch="family",
        conflicts=conflicts,
        citations=citations,
    )

    assert "الخلاصة" in response
    assert "درجة الثقة" in response
    assert "الأساس القانوني" in response
    assert "المصادر" in response
    assert "تنبيه" in response
    assert "[1]" in response and "[2]" in response
    assert "تعارض" in response


def test_detect_source_conflicts_flags_opposite_positions_without_metadata_anchor() -> None:
    """Detect lexical conflicts even when citations lack formal law metadata."""
    citations = [
        {
            "index": 1,
            "citation_marker": "[1]",
            "kind": "document",
            "title": "اختصاص محكمة الأسرة",
            "citation_label": "اختصاص محكمة الأسرة - مؤيد",
            "excerpt": "يجوز رفع الدعوى أمام محكمة الأسرة في هذه الحالة.",
        },
        {
            "index": 2,
            "citation_marker": "[2]",
            "kind": "document",
            "title": "اختصاص محكمة الأسرة",
            "citation_label": "اختصاص محكمة الأسرة - معارض",
            "excerpt": "لا يجوز رفع الدعوى أمام محكمة الأسرة في هذه الحالة.",
        },
    ]

    conflicts = _detect_source_conflicts(citations)
    response = _build_signal_conflict_response(
        query="هل يجوز رفع الدعوى أمام محكمة الأسرة؟",
        legal_branch="family",
        conflicts=conflicts,
        citations=citations,
    )

    assert len(conflicts) == 1
    assert conflicts[0].marker_a == "[1]"
    assert conflicts[0].marker_b == "[2]"
    assert conflicts[0].reason == "allow_vs_disallow"
    assert "تعارض" in response
    assert "[1]" in response and "[2]" in response


def test_salvage_unsectioned_answer_builds_required_sections_from_cited_lines() -> None:
    """Promote cited free-form lines into the final five-section contract."""
    citations = [
        {
            "index": 1,
            "citation_marker": "[1]",
            "citation_label": "قانون الأحوال الشخصية",
            "title": "قانون الأحوال الشخصية",
            "excerpt": "تختص محكمة الأسرة بنظر دعاوى النفقة.",
            "legal_branch": "family",
            "kind": "document",
        }
    ]
    answer = (
        "تختص محكمة الأسرة بنظر دعوى النفقة [1].\n"
        "ينص المرجع المرفوع على اختصاص محكمة الأسرة بهذه المنازعات [1]."
    )

    salvaged = _salvage_unsectioned_answer(answer, citations)
    assert salvaged.startswith("الخلاصة\n")
    assert "\n\nدرجة الثقة\n" in salvaged
    assert "\n\nالأساس القانوني\n" in salvaged
    assert "\n\nالمصادر\n" in salvaged
    assert "[1]" in salvaged


def test_extract_json_payload_accepts_wrapped_json_output() -> None:
    """Parse structured JSON even when the provider wraps it in fences."""
    payload = _extract_json_payload(
        "```json\n"
        '{"summary":["تختص محكمة الأسرة [1]."],'
        '"legal_basis":["ينص المصدر على الاختصاص [1]."],'
        '"source_indexes":[1],'
        '"notice":"هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."}\n'
        "```"
    )

    assert payload is not None
    assert payload["source_indexes"] == [1]


def test_attempt_structured_generation_renders_final_sections_from_json() -> None:
    """Render a JSON-first provider answer into the final legal contract."""
    citations = [
        {
            "index": 1,
            "citation_marker": "[1]",
            "citation_label": "قانون الأحوال الشخصية",
            "title": "قانون الأحوال الشخصية",
            "excerpt": "تختص محكمة الأسرة بنظر دعاوى النفقة.",
            "legal_branch": "family",
            "kind": "document",
        }
    ]

    class FakeProvider:
        def generate(self, messages, model_key=None, temperature=0.0):  # noqa: ANN001, ANN201
            return (
                '{"summary":["تختص محكمة الأسرة بنظر دعوى النفقة [1]."],'
                '"legal_basis":["يفيد النص المعروض باختصاص محكمة الأسرة بدعاوى النفقة [1]."],'
                '"source_indexes":[1],'
                '"notice":"هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."}'
            )

    answer, raw_output = _attempt_structured_generation(
        query="ما المحكمة المختصة بدعوى نفقة؟",
        legal_branch="family",
        citations=citations,
        conflicts=[],
        provider=FakeProvider(),
        model_key=None,
    )

    assert raw_output
    assert answer is not None
    assert "الخلاصة" in answer
    assert "درجة الثقة" in answer
    assert "الأساس القانوني" in answer
    assert "المصادر" in answer
    assert "تنبيه" in answer
    assert "[1]" in answer


def test_section_body_ignores_heading_word_inside_other_sections() -> None:
    from app.services.chat_service import _extract_section_body

    answer = ("الخلاصة\n- نص [1]\n\nدرجة الثقة\n- متوسطة: اختلافات بين بعض المصادر الأضعف\n\n"
              "الأساس القانوني\n- المادة [1]\n\nالمصادر\n- [1] قانون العمل\n\nتنبيه\nنص")
    assert _extract_section_body(answer, "المصادر") == "- [1] قانون العمل"


def test_different_articles_of_same_law_are_not_conflicts() -> None:
    from app.services.chat_service import _citations_share_anchor

    a = {"kind": "document", "law_number": "14", "law_year": "2025", "article_number": "54", "title": "قانون العمل"}
    b = {"kind": "document", "law_number": "14", "law_year": "2025", "article_number": "125", "title": "قانون العمل"}
    assert not _citations_share_anchor(a, b)


def test_generated_lines_drop_echoed_section_headings() -> None:
    from app.services.chat_service import _normalize_generated_lines

    assert _normalize_generated_lines(["الخلاصة", "- نص [1]"]) == ["- نص [1]"]
    assert _normalize_generated_lines("الخلاصة:\nنص [1]") == ["نص [1]"]
