from app.services.document_service import (
    _extract_metadata,
    _resolve_document_branch,
    build_chunks,
)


def test_build_chunks_preserves_article_metadata_and_branch() -> None:
    """Build chunks with article metadata and a family-law branch classification."""
    page_text = (
        "مادة 1\n"
        "تستحق الزوجة النفقة متى توافرت شروطها القانونية.\n\n"
        "مادة 2\n"
        "تختص محكمة الأسرة بنظر هذه المنازعات."
    )
    chunks = build_chunks(
        text=page_text,
        title="قانون الأحوال الشخصية ومحكمة الأسرة",
        page_texts=[page_text],
    )

    assert chunks
    assert any(chunk["metadata"]["article_number"] == "1" for chunk in chunks)
    assert all(chunk["metadata"]["legal_branch"] == "family" for chunk in chunks)


def test_extract_metadata_captures_law_year_court_and_decision_variants() -> None:
    """Capture richer legal metadata from common Egyptian law references."""
    metadata = _extract_metadata(
        text=(
            "القانون رقم 10 لسنة 2004.\n"
            "الطعن رقم 1234/56 جلسة 12/01/2024.\n"
            "محكمة القضاء الإداري قضت بإلغاء القرار الإداري."
        ),
        title="دعوى أمام مجلس الدولة",
        page=3,
    )

    assert metadata["law_number"] == "10"
    assert metadata["law_year"] == "2004"
    assert metadata["court"] == "محكمة القضاء الإداري"
    assert metadata["decision_number"] == "1234/56"
    assert metadata["decision_date"] == "12/01/2024"
    assert metadata["legal_branch"] == "administrative"


def test_extract_metadata_supports_ordinal_articles() -> None:
    """Read ordinal Arabic article headings such as `المادة الأولى`."""
    metadata = _extract_metadata(
        text="المادة الأولى: تختص محكمة الأسرة بنظر هذه المنازعات.",
        title="قانون الأحوال الشخصية",
        page=1,
    )

    assert metadata["article_number"] == "1"
    assert metadata["court"] == "محكمة الأسرة"
    assert metadata["legal_branch"] == "family"


def test_resolve_document_branch_uses_manual_override() -> None:
    """Apply the explicit upload branch even when automatic detection differs."""
    chunk_payloads = [
        {
            "text": "تختص محكمة الأسرة بنظر دعاوى النفقة.",
            "metadata": {"legal_branch": "family"},
        }
    ]

    branch, auto_branch = _resolve_document_branch(
        title="عريضة دعوى",
        full_text="تختص محكمة الأسرة بنظر دعاوى النفقة.",
        chunk_payloads=chunk_payloads,
        legal_branch_override="civil",
    )

    assert branch == "civil"
    assert auto_branch == "family"


def test_resolve_document_branch_uses_chunk_majority_when_document_level_is_general() -> None:
    """Promote the dominant chunk branch when whole-document detection is weak."""
    chunk_payloads = [
        {"text": "نص عمالي 1", "metadata": {"legal_branch": "labor"}},
        {"text": "نص عمالي 2", "metadata": {"legal_branch": "labor"}},
        {"text": "نص عام", "metadata": {"legal_branch": "general"}},
    ]

    branch, auto_branch = _resolve_document_branch(
        title="مذكرة قانونية",
        full_text="نص عام لا يحمل مؤشرات كافية.",
        chunk_payloads=chunk_payloads,
        legal_branch_override=None,
    )

    assert auto_branch == "general"
    assert branch == "labor"


def test_article_chunks_inherit_law_reference_from_heading() -> None:
    from app.services.document_service import build_chunks

    chunks = build_chunks("القانون رقم 10 لسنة 2004\nالمادة 1\nيجوز رفع الدعوى.\nالمادة 2\nنص آخر.", "law", [])
    articles = [c["metadata"] for c in chunks if c["metadata"].get("article_number")]
    assert articles and all(m["law_number"] == "10" and m["law_year"] == "2004" for m in articles)


def test_repair_visual_arabic_fixes_gazette_style_text() -> None:
    import unicodedata
    from app.services.document_service import repair_visual_arabic

    visual = "ﻗﺎﻨﻭﻥ ﺭﻗﻡ ٤١ ﻟﺴﻨﺔ ٥٢٠٢ ﻤﺎﺩﺓ )٥٢١("
    fixed = repair_visual_arabic(visual)
    assert fixed == "قانون رقم ١٤ لسنة ٢٠٢٥ مادة (١٢٥)"
    normal = "قانون رقم ١٤ لسنة ٢٠٢٥"
    assert repair_visual_arabic(normal) == normal  # ordinary text is untouched
    assert repair_visual_arabic("ﻤﺎﺩﺓ )۹۲۱(") == "مادة (١٢٩)"  # Persian digits too
    assert repair_visual_arabic("ﻤﺎﺩﺓ \ue823)۹۲۱(") == "مادة (١٢٩)"  # private-use glyphs dropped
    assert unicodedata.is_normalized("NFC", fixed)


def test_safe_filename_keeps_arabic_and_drops_path_parts() -> None:
    from app.services.document_service import _safe_filename

    assert _safe_filename("قانون العمل 14.pdf") == "قانون_العمل_14.pdf"
    assert _safe_filename("../../etc/passwd") == "passwd"
