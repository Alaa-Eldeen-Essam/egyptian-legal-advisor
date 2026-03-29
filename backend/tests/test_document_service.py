from app.services.document_service import build_chunks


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
