from app.utils.legal_branches import (
    classify_legal_branch,
    legal_branch_label,
    normalize_branch_filter,
    normalize_legal_text,
)


def test_classify_family_branch_from_title_and_text() -> None:
    """Classify family-law material using Arabic title and content hints."""
    branch = classify_legal_branch(
        "قضية نفقة أمام محكمة الأسرة",
        "تطالب الزوجة بالنفقة وحضانة الصغير وفق أحكام الأحوال الشخصية.",
    )
    assert branch == "family"


def test_classify_constitutional_branch_from_court() -> None:
    """Prefer the court signal when the Supreme Constitutional Court is present."""
    branch = classify_legal_branch(
        "دعوى دستورية",
        "طلب الحكم بعدم دستورية النص.",
        court="المحكمة الدستورية العليا",
    )
    assert branch == "constitutional"


def test_normalize_branch_filter_rejects_unknown_values() -> None:
    """Collapse unsupported branch filters back to `all`."""
    assert normalize_branch_filter("unknown-branch") == "all"


def test_normalize_legal_text_and_label() -> None:
    """Normalize Arabic text and expose the branch display label."""
    assert normalize_legal_text("الأُسْرَة") == "الاسره"
    assert legal_branch_label("administrative") == "مجلس الدولة"
