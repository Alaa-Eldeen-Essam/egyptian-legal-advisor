"""Utilities for classifying and describing legal branches."""

from __future__ import annotations

import re
from typing import Final


STORED_LEGAL_BRANCHES: Final[tuple[str, ...]] = (
    "general",
    "family",
    "criminal_felony",
    "criminal_misdemeanor",
    "civil",
    "commercial",
    "labor",
    "administrative",
    "constitutional",
)

FILTER_LEGAL_BRANCHES: Final[tuple[str, ...]] = ("all", *STORED_LEGAL_BRANCHES)

LEGAL_BRANCH_LABELS_AR: Final[dict[str, str]] = {
    "all": "جميع الفروع",
    "general": "عام",
    "family": "محكمة الأسرة",
    "criminal_felony": "جنايات",
    "criminal_misdemeanor": "جنح",
    "civil": "مدني",
    "commercial": "تجاري",
    "labor": "عمال",
    "administrative": "مجلس الدولة",
    "constitutional": "دستوري",
}

LEGAL_BRANCH_SEARCH_HINTS_AR: Final[dict[str, str]] = {
    "all": "القانون المصري",
    "general": "القانون المصري",
    "family": "محكمة الأسرة والأحوال الشخصية في القانون المصري",
    "criminal_felony": "جنايات والقانون الجنائي المصري",
    "criminal_misdemeanor": "جنح والقانون الجنائي المصري",
    "civil": "القانون المدني المصري",
    "commercial": "القانون التجاري المصري",
    "labor": "قانون العمل المصري",
    "administrative": "مجلس الدولة والقانون الإداري المصري",
    "constitutional": "المحكمة الدستورية العليا والقانون الدستوري المصري",
}

_ARABIC_NORMALIZE_RE = re.compile(r"[\u064B-\u065F\u0670]")
_NON_TEXT_RE = re.compile(r"[^\w\u0600-\u06FF]+")

_LEGAL_BRANCH_KEYWORDS: Final[dict[str, tuple[str, ...]]] = {
    "family": (
        "محكمه الاسره",
        "محكمة الاسرة",
        "الاسره",
        "الأسرة",
        "احوال شخصيه",
        "أحوال شخصية",
        "نفقه",
        "نفقة",
        "حضانه",
        "حضانة",
        "طلاق",
        "خلع",
        "رؤيه",
        "رؤية",
        "نسب",
        "وصايه",
        "وصاية",
    ),
    "criminal_felony": (
        "جنايات",
        "جنايه",
        "جناية",
        "محكمه الجنايات",
        "محكمة الجنايات",
        "قتل عمد",
        "اتجار",
        "مخدرات",
        "سلاح",
        "سرقه بالاكراه",
        "سرقة بالإكراه",
    ),
    "criminal_misdemeanor": (
        "جنح",
        "جنحه",
        "جنحة",
        "محكمه الجنح",
        "محكمة الجنح",
        "مخالفه",
        "مخالفة",
    ),
    "civil": (
        "مدني",
        "تعويض",
        "مسؤوليه مدنيه",
        "مسئوليه مدنيه",
        "المسؤولية المدنية",
        "ايجار",
        "إيجار",
        "ملكيه",
        "ملكية",
        "حيازه",
        "حيازة",
    ),
    "commercial": (
        "تجاري",
        "شركات",
        "افلاس",
        "إفلاس",
        "اوراق تجاريه",
        "أوراق تجارية",
        "شيك",
        "بنك",
        "استثمار",
    ),
    "labor": (
        "عمال",
        "قانون العمل",
        "عامل",
        "اجور",
        "أجور",
        "فصل تعسفي",
        "صاحب العمل",
        "علاقه العمل",
        "علاقة العمل",
    ),
    "administrative": (
        "مجلس الدوله",
        "مجلس الدولة",
        "اداري",
        "إداري",
        "قرار اداري",
        "قرار إداري",
        "جهه اداريه",
        "جهة إدارية",
        "الغاء القرار",
        "إلغاء القرار",
    ),
    "constitutional": (
        "دستوري",
        "المحكمه الدستوريه",
        "المحكمة الدستورية",
        "عدم دستوريه",
        "عدم دستورية",
        "الدستوريه العليا",
        "الدستورية العليا",
    ),
}


def normalize_legal_text(text: str) -> str:
    """Normalize Arabic-heavy legal text for branch heuristics.

    Args:
        text: Raw text to normalize.

    Returns:
        str: Lowercased and lightly normalized text suitable for keyword checks.
    """
    text = _ARABIC_NORMALIZE_RE.sub("", text or "")
    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
        "ة": "ه",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = _NON_TEXT_RE.sub(" ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def legal_branch_label(branch: str) -> str:
    """Return the Arabic display label for a legal branch.

    Args:
        branch: Stored or filter branch key.

    Returns:
        str: Arabic label used in prompts and the UI.
    """
    return LEGAL_BRANCH_LABELS_AR.get(branch, LEGAL_BRANCH_LABELS_AR["general"])


def legal_branch_search_hint(branch: str) -> str:
    """Return a search hint phrase for a selected legal branch.

    Args:
        branch: Stored or filter branch key.

    Returns:
        str: Arabic hint phrase for query expansion.
    """
    return LEGAL_BRANCH_SEARCH_HINTS_AR.get(branch, LEGAL_BRANCH_SEARCH_HINTS_AR["general"])


def classify_legal_branch(
    title: str,
    text: str,
    court: str | None = None,
) -> str:
    """Classify a document or chunk into a legal branch using heuristics.

    Args:
        title: Document title or filename stem.
        text: Extracted legal text or chunk text.
        court: Optional detected court name used as a strong signal.

    Returns:
        str: Stored branch key. Falls back to ``general`` when ambiguous.
    """
    normalized_title = normalize_legal_text(title)
    normalized_text = normalize_legal_text(text[:8000])
    normalized_court = normalize_legal_text(court or "")

    if "الدستوريه" in normalized_court or "المحكمه الدستوريه" in normalized_court:
        return "constitutional"
    if "مجلس الدوله" in normalized_court:
        return "administrative"

    scores = {branch: 0 for branch in STORED_LEGAL_BRANCHES if branch != "general"}
    for branch, keywords in _LEGAL_BRANCH_KEYWORDS.items():
        for keyword in keywords:
            normalized_keyword = normalize_legal_text(keyword)
            if normalized_keyword and normalized_keyword in normalized_title:
                scores[branch] += 3
            if normalized_keyword and normalized_keyword in normalized_text:
                scores[branch] += 1

    best_branch, best_score = max(scores.items(), key=lambda item: item[1], default=("general", 0))
    return best_branch if best_score > 0 else "general"


def normalize_branch_filter(branch: str | None) -> str:
    """Normalize an incoming branch filter into a supported key.

    Args:
        branch: Requested branch filter value.

    Returns:
        str: Normalized branch filter key.
    """
    candidate = (branch or "all").strip().lower()
    return candidate if candidate in FILTER_LEGAL_BRANCHES else "all"
