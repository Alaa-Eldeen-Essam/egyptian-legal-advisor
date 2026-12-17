from __future__ import annotations

from dataclasses import dataclass
import json
from itertools import combinations
import re
from typing import Any, Iterable

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.models import Conversation, Message
from app.prompts import render_chat_system_prompt
from app.schemas import ChatStreamRequest
from app.services.provider_client import ProviderManager
from app.services.retrieval_service import SourceEvidence, retrieve_local_sources, retrieve_web_sources
from app.utils.legal_branches import legal_branch_label, normalize_branch_filter, normalize_legal_text


settings = get_settings()
LEGAL_RESPONSE_SECTIONS = ("الخلاصة", "درجة الثقة", "الأساس القانوني", "المصادر", "تنبيه")
CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")
DISCLAIMER_TEXT = "هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
DISCLAIMER_RE = re.compile(r"لا\s+يغني\s+عن\s+استشارة\s+محام")
PRESENTATION_NOISE_RE = re.compile(r"^(?:[-*_]{3,}|[`~]{3,})$")
JSON_OBJECT_RE = re.compile(r"\{.*\}", flags=re.DOTALL)
CONFLICT_NOTICE_RE = re.compile(r"(?:تعارض|تباين|تختلف|يتعارض|خلاف)")
CONFIDENCE_SECTION_RE = re.compile(r"(?:عالية|متوسطة|منخفضة|تعارض|غير كافية)")
CONFLICT_POLARITY_GROUPS = (
    (
        "allow_vs_disallow",
        ("يجوز", "يحق", "مسموح", "مباح", "يلتزم", "يستحق"),
        ("لا يجوز", "لا يحق", "يحظر", "يمتنع", "محظور", "غير جائز"),
    ),
    (
        "competence_vs_incompetence",
        ("يختص", "مختص", "الاختصاص", "تختص"),
        ("عدم الاختصاص", "لا يختص", "غير مختص", "لا تختص"),
    ),
    (
        "validity_vs_invalidity",
        ("صحيح", "الصحة", "سليم", "نافذ", "مشروعية", "مشروع"),
        ("باطل", "البطلان", "عدم الصحة", "غير مشروع", "عدم المشروعية"),
    ),
    (
        "accept_vs_reject",
        ("قبول", "يقبل", "تأييد", "يلزم"),
        ("رفض", "عدم قبول", "يرفض", "إلغاء", "انتفاء"),
    ),
    (
        "constitutional_vs_unconstitutional",
        ("دستورية",),
        ("عدم دستورية",),
    ),
)


@dataclass(frozen=True)
class ConflictSignal:
    """Rule-based signal that two sources conflict on the same legal point.

    Attributes:
        marker_a: First citation marker participating in the conflict.
        marker_b: Second citation marker participating in the conflict.
        reason: Human-readable reason for the detected conflict.
    """

    marker_a: str
    marker_b: str
    reason: str
POSITIVE_CONFLICT_CUES = tuple(
    normalize_legal_text(value)
    for value in (
        "يجوز",
        "يختص",
        "مختص",
        "تستحق",
        "يلتزم",
        "ينعقد الاختصاص",
        "صحيح",
        "قبول",
    )
)
NEGATIVE_CONFLICT_CUES = tuple(
    normalize_legal_text(value)
    for value in (
        "لا يجوز",
        "غير جائز",
        "عدم اختصاص",
        "غير مختص",
        "لا تستحق",
        "لا يلزم",
        "بطلان",
        "رفض",
        "عدم قبول",
        "يلغى",
        "الغاء",
    )
)
INTERNAL_CITATION_FIELDS = {"grounding_text", "preview_excerpt"}
CONFIDENCE_LABELS = {
    "high": "عالية",
    "medium": "متوسطة",
    "low": "منخفضة",
    "conflict": "تعارض",
    "insufficient": "غير كافية",
}
ANSWER_BASIS_LABELS = {
    "official": "رسمي",
    "library": "مكتبي",
    "supplementary": "تكميلي",
    "mixed": "مختلط",
}


def _conversation_title_from_message(message: str) -> str:
    """Build a short conversation title from the user's first message.

    Args:
        message: Raw first user message.

    Returns:
        str: Trimmed conversation title suitable for the sidebar.
    """
    title = message.strip().splitlines()[0] if message.strip() else ""
    title = title[:60]
    return title or "محادثة جديدة"


def get_or_create_conversation(db: Session, conversation_id: int | None, first_message: str | None = None) -> Conversation:
    """Fetch an existing conversation or create a new one for this turn.

    Args:
        db: Request-scoped database session.
        conversation_id: Existing conversation id, if the turn should append.
        first_message: User message used when creating a new conversation.

    Returns:
        Conversation: Existing or newly created conversation row.

    Raises:
        HTTPException: If ``conversation_id`` is provided but not found.
    """
    if conversation_id is not None:
        conversation = db.get(Conversation, conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return conversation

    conversation = Conversation(title=_conversation_title_from_message(first_message or ""))
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def _serialize_source(source: SourceEvidence, index: int) -> dict:
    """Normalize a source into the citation payload stored on assistant messages.

    Args:
        source: Evidence object produced by retrieval.
        index: One-based citation index used in the answer.

    Returns:
        dict: Citation payload stored on the assistant message.
    """
    payload = source.to_message_citation()
    if source.grounding_text:
        payload["grounding_text"] = source.grounding_text
    if source.preview_excerpt:
        payload["preview_excerpt"] = source.preview_excerpt
    payload["index"] = index
    payload["citation_marker"] = f"[{index}]"
    return payload


def _citation_analysis_text(citation: dict) -> str:
    """Return the internal evidence body used for prompts and conflict checks.

    Args:
        citation: Serialized citation payload.

    Returns:
        str: Full grounding text when available, otherwise the display excerpt.
    """
    return str(citation.get("grounding_text") or citation.get("excerpt") or "").strip()


def _citation_display_excerpt(citation: dict, max_chars: int = 320) -> str:
    """Return a compact preview snippet suitable for rendered answer text.

    Args:
        citation: Serialized citation payload.
        max_chars: Maximum number of characters to keep in the preview.

    Returns:
        str: One-line preview snippet for UI and fallback rendering.
    """
    excerpt = str(citation.get("excerpt") or citation.get("preview_excerpt") or "").strip()
    if not excerpt:
        excerpt = _citation_analysis_text(citation)
    excerpt = excerpt.replace("\n", " ").strip()
    return excerpt[:max_chars].strip()


def _public_citation_payload(citation: dict) -> dict:
    """Strip internal-only grounding fields before persistence or API output.

    Args:
        citation: Internal citation payload used during answer generation.

    Returns:
        dict: Citation payload safe to store on messages and return to clients.
    """
    return {
        key: value
        for key, value in citation.items()
        if key not in INTERNAL_CITATION_FIELDS
    }


def _public_citation_payloads(citations: list[dict]) -> list[dict]:
    """Return citation payloads safe for persistence and client responses.

    Args:
        citations: Internal citations used during answer generation.

    Returns:
        list[dict]: Sanitized citations with internal grounding fields removed.
    """
    return [_public_citation_payload(citation) for citation in citations]


def _citation_reference_key(citation: dict) -> tuple[str, str] | None:
    """Build a comparable legal-reference key for conflict detection.

    Args:
        citation: Serialized citation payload.

    Returns:
        tuple[str, str] | None: Stable group key and human-readable label when
        the citation exposes enough metadata to compare authoritative sources.
    """
    law_number = str(citation.get("law_number") or "").strip()
    law_year = str(citation.get("law_year") or "").strip()
    article_number = str(citation.get("article_number") or "").strip()
    court = normalize_legal_text(str(citation.get("court") or "").strip())
    decision_number = str(citation.get("decision_number") or "").strip()

    if court and decision_number:
        return (
            f"case:{court}:{decision_number}",
            f"{citation.get('court')} رقم {decision_number}",
        )
    if law_number and article_number:
        label = f"القانون رقم {law_number}"
        if law_year:
            label += f" لسنة {law_year}"
        label += f" - المادة {article_number}"
        return (f"law_article:{law_number}:{article_number}", label)
    if law_number:
        label = f"القانون رقم {law_number}"
        if law_year:
            label += f" لسنة {law_year}"
        return (f"law:{law_number}", label)
    return None


def _excerpt_polarity(excerpt: str) -> int:
    """Estimate whether an excerpt is directive-positive, negative, or neutral.

    Args:
        excerpt: Citation excerpt text.

    Returns:
        int: ``1`` for positive/directive language, ``-1`` for negative or
        restrictive language, and ``0`` when no strong cue is detected.
    """
    normalized_excerpt = normalize_legal_text(excerpt or "")
    negative_hits = [cue for cue in NEGATIVE_CONFLICT_CUES if cue and cue in normalized_excerpt]
    if negative_hits:
        cleaned_excerpt = normalized_excerpt
        for cue in negative_hits:
            cleaned_excerpt = cleaned_excerpt.replace(cue, " ")
        positive_hits = sum(1 for cue in POSITIVE_CONFLICT_CUES if cue and cue in cleaned_excerpt)
        if not positive_hits:
            return -1
    positive_hits = sum(1 for cue in POSITIVE_CONFLICT_CUES if cue and cue in normalized_excerpt)
    if positive_hits:
        return 1
    if negative_hits:
        return -1
    return 0


def _detect_authority_conflicts(citations: list[dict]) -> list[dict]:
    """Detect deterministic source conflicts before answer generation.

    Args:
        citations: Serialized citations selected for the current answer.

    Returns:
        list[dict]: Conflict groups with markers, labels, and conflict reasons.
    """
    grouped: dict[str, dict] = {}
    for citation in citations:
        reference = _citation_reference_key(citation)
        if reference is None:
            continue
        key, label = reference
        group = grouped.setdefault(key, {"label": label, "citations": []})
        group["citations"].append(citation)

    conflicts: list[dict] = []
    for group in grouped.values():
        grouped_by_support: dict[str, list[dict]] = {}
        for citation in group["citations"]:
            if not _is_strong_citation(citation):
                continue
            grouped_by_support.setdefault(_citation_support_level(citation), []).append(citation)

        for support_level, support_citations in grouped_by_support.items():
            if len(support_citations) < 2:
                continue

            years = sorted(
                {
                    str(citation.get("law_year") or "").strip()
                    for citation in support_citations
                    if str(citation.get("law_year") or "").strip()
                }
            )
            decision_dates = sorted(
                {
                    str(citation.get("decision_date") or "").strip()
                    for citation in support_citations
                    if str(citation.get("decision_date") or "").strip()
                }
            )
            polarities = {_excerpt_polarity(_citation_analysis_text(citation)) for citation in support_citations}
            if not (1 in polarities and -1 in polarities):
                continue

            reasons = ["excerpt_polarity_conflict"]
            if len(years) > 1:
                reasons.append(f"law_year_mismatch:{','.join(years)}")
            if len(decision_dates) > 1:
                reasons.append(f"decision_date_mismatch:{','.join(decision_dates)}")

            markers = [citation["citation_marker"] for citation in support_citations]
            conflicts.append(
                {
                    "label": f"{group['label']} ({_citation_support_label({'kind': 'web', 'support_level': support_level})})",
                    "reasons": reasons,
                    "markers": markers,
                    "citations": support_citations,
                }
            )

    return conflicts


def _humanize_conflict_reasons(reasons: list[str]) -> str:
    """Convert internal conflict reason codes into readable Arabic text.

    Args:
        reasons: Internal conflict reason strings.

    Returns:
        str: Human-readable Arabic summary of the detected conflict.
    """
    rendered: list[str] = []
    for reason in reasons:
        if reason.startswith("law_year_mismatch:"):
            rendered.append(f"اختلاف سنة القانون المشار إليها ({reason.split(':', 1)[1]})")
        elif reason.startswith("decision_date_mismatch:"):
            rendered.append(f"اختلاف تاريخ الحكم أو القرار ({reason.split(':', 1)[1]})")
        elif reason == "excerpt_polarity_conflict":
            rendered.append("تعارض دلالي بين مضمون الاستشهادات")
    return "؛ ".join(rendered) if rendered else "وجود تعارض بين المصادر المعروضة"


def _build_conflict_response(query: str, legal_branch: str, conflicts: list[dict], citations: list[dict]) -> str:
    """Build a deterministic answer when authoritative sources conflict.

    Args:
        query: Raw user question.
        legal_branch: Normalized legal-branch filter.
        conflicts: Deterministic conflict groups detected from citations.
        citations: Serialized citations used to build the response.

    Returns:
        str: Structured Arabic answer that surfaces the conflict explicitly.
    """
    if not conflicts:
        return _build_insufficient_evidence_answer(legal_branch)

    used_markers: list[str] = []
    summary_lines: list[str] = []
    basis_lines: list[str] = []
    for conflict in conflicts[:3]:
        markers = " ".join(conflict["markers"])
        used_markers.extend(conflict["markers"])
        summary_lines.append(
            f"- تظهر المصادر المتاحة تعارضًا في المرجع {conflict['label']}، لذلك لا يمكن تقديم إجابة قانونية قاطعة على السؤال '{query}' قبل ترجيح المرجع الأحدث أو الأخص {markers}."
        )
        reason_text = _humanize_conflict_reasons(conflict["reasons"])
        basis_lines.append(
            f"- تم رصد تعارض مباشر في {conflict['label']} بسبب {reason_text}، وهو ما يستلزم عرض التعارض بدل الجزم بقاعدة واحدة {markers}."
        )
        for citation in conflict["citations"]:
            excerpt = _citation_display_excerpt(citation, max_chars=260)
            basis_lines.append(
                f"- {citation['citation_marker']} {citation.get('citation_label') or citation.get('title') or 'مصدر'}: {excerpt}"
            )

    unique_markers = []
    for marker in used_markers:
        if marker not in unique_markers:
            unique_markers.append(marker)
    sources_body = _rebuild_sources_section(citations, unique_markers)
    return (
        "الخلاصة\n"
        + "\n".join(summary_lines)
        + "\n\nدرجة الثقة\n"
        + _confidence_line("conflict", "mixed")
        + "\n\nالأساس القانوني\n"
        + "\n".join(basis_lines)
        + "\n\nالمصادر\n"
        + sources_body
        + "\n\nتنبيه\n"
        + f"توجد مؤشرات تعارض بين المصادر المعتمدة، لذلك تم عرض التعارض صراحةً بدل تقديم إجابة نهائية واحدة. {DISCLAIMER_TEXT}"
    ).strip()


def _humanize_signal_conflict_reason(reason: str) -> str:
    """Render a rule-based conflict reason into readable Arabic text.

    Args:
        reason: Internal lexical conflict reason key.

    Returns:
        str: Human-readable Arabic reason for the detected conflict.
    """
    mapping = {
        "allow_vs_disallow": "تعارض بين الإباحة والمنع",
        "competence_vs_incompetence": "تعارض بين تقرير الاختصاص ونفيه",
        "validity_vs_invalidity": "تعارض بين الصحة والبطلان",
        "accept_vs_reject": "تعارض بين القبول والرفض",
        "constitutional_vs_unconstitutional": "تعارض بين الدستورية وعدم الدستورية",
    }
    return mapping.get(reason, "تعارض دلالي مباشر بين المصدرين")


def _build_signal_conflict_response(
    query: str,
    legal_branch: str,
    conflicts: list[ConflictSignal],
    citations: list[dict],
) -> str:
    """Build a deterministic answer for lexical source conflicts.

    Args:
        query: Raw user question.
        legal_branch: Normalized legal-branch filter.
        conflicts: Rule-based lexical conflicts detected between citations.
        citations: Serialized citations used to build the response.

    Returns:
        str: Structured Arabic answer that surfaces the detected conflicts.
    """
    if not conflicts:
        return _build_insufficient_evidence_answer(legal_branch)

    citation_by_marker = {citation["citation_marker"]: citation for citation in citations}
    summary_lines: list[str] = []
    basis_lines: list[str] = []
    used_markers: list[str] = []

    for conflict in conflicts[:3]:
        markers = [conflict.marker_a, conflict.marker_b]
        used_markers.extend(markers)
        reason_text = _humanize_signal_conflict_reason(conflict.reason)
        summary_lines.append(
            f"- يظهر تعارض مباشر بين المصدرين {conflict.marker_a} و{conflict.marker_b} حول السؤال '{query}'، لذلك لا يجوز الجزم بإجابة قانونية واحدة قبل ترجيح المرجع الأحدث أو الأخص."
        )
        basis_lines.append(
            f"- تم رصد {reason_text} بين {conflict.marker_a} و{conflict.marker_b} على النقطة القانونية محل السؤال."
        )
        for marker in markers:
            citation = citation_by_marker.get(marker)
            if citation is None:
                continue
            excerpt = _citation_display_excerpt(citation, max_chars=260)
            basis_lines.append(
                f"- {marker} {citation.get('citation_label') or citation.get('title') or 'مصدر'}: {excerpt}"
            )

    unique_markers: list[str] = []
    for marker in used_markers:
        if marker not in unique_markers:
            unique_markers.append(marker)
    sources_body = _rebuild_sources_section(citations, unique_markers)
    return (
        "الخلاصة\n"
        + "\n".join(summary_lines)
        + "\n\nدرجة الثقة\n"
        + _confidence_line("low", "mixed", soft_conflicts=True)
        + "\n\nالأساس القانوني\n"
        + "\n".join(basis_lines)
        + "\n\nالمصادر\n"
        + sources_body
        + "\n\nتنبيه\n"
        + f"توجد مؤشرات اختلاف بين بعض المصادر، لذلك عُرض هذا الاختلاف صراحةً مع تخفيف درجة الثقة بدلاً من إخفائه. {DISCLAIMER_TEXT}"
    ).strip()


def _answer_contract(citations: list[dict]) -> str:
    """Build the exact output contract shown to the model.

    Args:
        citations: Serialized citations available for the answer.

    Returns:
        str: Arabic answer template using the available citation markers.
    """
    marker_examples = ", ".join(citation["citation_marker"] for citation in citations[:6]) or "[1]"
    return (
        "الخلاصة\n"
        f"- اكتب من نقطة إلى ثلاث نقاط قصيرة، وكل نقطة يجب أن تنتهي باستشهاد من الاستشهادات المتاحة مثل {marker_examples}.\n\n"
        "درجة الثقة\n"
        "- اكتب سطراً واحداً يبدأ بدرجة الثقة: عالية أو متوسطة أو منخفضة أو تعارض أو غير كافية، ثم اذكر سبب الدرجة بإيجاز.\n\n"
        "الأساس القانوني\n"
        f"- اذكر النص أو المادة أو الحكم المعتمد، وكل سطر يجب أن ينتهي باستشهاد صحيح مثل {marker_examples}.\n\n"
        "المصادر\n"
        "- اكتب سطراً مستقلاً لكل مصدر مستخدم، بصيغة تبدأ برقم الاستشهاد ثم اسم المصدر.\n"
        "- إذا كان المصدر غير رسمي أو تكميلياً أو مرجعياً فاذكر وصف قوته صراحة في نفس السطر.\n\n"
        "تنبيه\n"
        f"{DISCLAIMER_TEXT}"
    )


def _build_generation_user_prompt(query: str, legal_branch: str, citations: list[dict]) -> str:
    """Build the final user prompt that requests a contract-compliant answer.

    Args:
        query: Raw user legal question.
        legal_branch: Normalized branch filter for the current turn.
        citations: Serialized citations available for the answer.

    Returns:
        str: User-facing generation prompt appended after the evidence prompt.
    """
    markers = ", ".join(citation["citation_marker"] for citation in citations[:8]) or "[1]"
    branch_label = legal_branch_label(legal_branch) if legal_branch != "all" else "جميع الفروع القانونية"
    return (
        f"السؤال القانوني: {query}\n"
        f"الفرع القانوني المطلوب: {branch_label}\n"
        f"الاستشهادات المسموح بها فقط: {markers}\n"
        "تحقق داخلياً قبل الإرسال النهائي من الشروط الآتية:\n"
        "1. الأقسام الخمسة موجودة بالترتيب: الخلاصة، درجة الثقة، الأساس القانوني، المصادر، تنبيه.\n"
        "2. كل سطر في الخلاصة والأساس القانوني ينتهي باستشهاد صحيح من القائمة المتاحة.\n"
        "3. قسم درجة الثقة يحتوي سطراً واحداً واضحاً يذكر الدرجة وسببها بإيجاز.\n"
        "4. قسم المصادر يذكر فقط الاستشهادات المستخدمة فعلاً في الرد.\n"
        "5. إذا استخدمت مرجعاً غير رسمي أو مرجعياً فلا تصفه كمصدر رسمي أو قطعي، واذكر وصفه صراحة في قسم المصادر وخفف درجة الثقة بحسب ذلك.\n"
        "6. لا تكرر أسماء الأقسام داخل جسم الأقسام، ولا تستخدم Markdown أو عناوين إضافية.\n"
        "أعط الرد النهائي فقط."
    )


def _build_contract_example_messages() -> list[dict]:
    """Return a compact few-shot example that demonstrates the required format.

    Returns:
        list[dict]: Example user and assistant messages used to anchor structure.
    """
    return [
        {
            "role": "user",
            "content": (
                "السؤال القانوني: من المحكمة المختصة بدعوى نفقة؟\n"
                "الفرع القانوني المطلوب: محكمة الأسرة\n"
                "الاستشهادات المسموح بها فقط: [1]\n"
                "أعط الرد النهائي فقط."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "الخلاصة\n"
                "- تختص محكمة الأسرة بنظر دعوى النفقة [1].\n\n"
                "درجة الثقة\n"
                "- عالية (رسمي): النتيجة مستندة إلى مصدر قانوني مباشر ومتسق [1].\n\n"
                "الأساس القانوني\n"
                "- ينص المصدر المعروض على اختصاص محكمة الأسرة بدعاوى النفقة [1].\n\n"
                "المصادر\n"
                "- [1] مثال لمصدر قانوني\n\n"
                "تنبيه\n"
                f"{DISCLAIMER_TEXT}"
            ),
        },
    ]


def _build_json_contract_example_messages() -> list[dict]:
    """Return a compact JSON-only example for provider-guided planning.

    Returns:
        list[dict]: Example user and assistant messages for structured output.
    """
    return [
        {
            "role": "user",
            "content": (
                "أعد الإجابة في JSON فقط.\n"
                "السؤال: من المحكمة المختصة بدعوى نفقة؟\n"
                "الفرع: محكمة الأسرة\n"
                "الاستشهادات المتاحة: [1]\n"
                "المصادر:\n"
                "مصدر [1]\n"
                "العنوان: مثال لمصدر قانوني\n"
                "النص الداعم: تختص محكمة الأسرة بنظر دعاوى النفقة."
            ),
        },
        {
            "role": "assistant",
            "content": json.dumps(
                {
                    "summary": ["تختص محكمة الأسرة بنظر دعوى النفقة [1]."],
                    "confidence": "عالية (رسمي): النتيجة مستندة إلى مصدر قانوني مباشر ومتسق.",
                    "legal_basis": ["يفيد النص المعروض باختصاص محكمة الأسرة بدعاوى النفقة [1]."],
                    "source_indexes": [1],
                    "notice": DISCLAIMER_TEXT,
                },
                ensure_ascii=False,
            ),
        },
    ]


def _citation_anchor_key(citation: dict) -> tuple[str, ...]:
    """Build a comparison key that groups sources about the same legal anchor.

    Args:
        citation: Serialized citation payload.

    Returns:
        tuple[str, ...]: Normalized anchor tokens used for conflict matching.
    """
    parts = [
        str(citation.get("law_number") or "").strip(),
        str(citation.get("law_year") or "").strip(),
        str(citation.get("article_number") or "").strip(),
        normalize_legal_text(str(citation.get("court") or "")),
        normalize_legal_text(str(citation.get("title") or citation.get("citation_label") or "")),
    ]
    return tuple(part for part in parts if part)


def _citations_share_anchor(citation_a: dict, citation_b: dict) -> bool:
    """Return whether two citations likely discuss the same legal point.

    Args:
        citation_a: First serialized citation.
        citation_b: Second serialized citation.

    Returns:
        bool: ``True`` when the citations share a useful anchor.
    """
    if citation_a.get("kind") != citation_b.get("kind"):
        return False
    article_a = str(citation_a.get("article_number") or "").strip()
    article_b = str(citation_b.get("article_number") or "").strip()
    if article_a and article_b and article_a != article_b:
        return False  # different articles of one law are different legal points, not a conflict
    anchor_a = _citation_anchor_key(citation_a)
    anchor_b = _citation_anchor_key(citation_b)
    if not anchor_a or not anchor_b:
        return False
    shared = set(anchor_a) & set(anchor_b)
    return bool(shared)


def _normalized_conflict_text(citation: dict) -> str:
    """Return normalized source text used for rule-based conflict checks.

    Args:
        citation: Serialized citation payload.

    Returns:
        str: Combined normalized title and excerpt text.
    """
    return normalize_legal_text(
        "\n".join(
            [
                str(citation.get("title") or ""),
                str(citation.get("citation_label") or ""),
                _citation_analysis_text(citation),
            ]
        )
    )


def _detect_source_conflicts(citations: list[dict]) -> list[ConflictSignal]:
    """Detect direct source conflicts using deterministic lexical rules.

    Args:
        citations: Serialized citations selected for the answer.

    Returns:
        list[ConflictSignal]: Detected conflict signals between sources.
    """
    conflicts: list[ConflictSignal] = []
    seen_pairs: set[tuple[str, str, str]] = set()

    for citation_a, citation_b in combinations(citations, 2):
        if not _citations_share_anchor(citation_a, citation_b):
            continue
        text_a = _normalized_conflict_text(citation_a)
        text_b = _normalized_conflict_text(citation_b)
        if not text_a or not text_b:
            continue

        for conflict_name, positive_terms, negative_terms in CONFLICT_POLARITY_GROUPS:
            positive_a = any(normalize_legal_text(term) in text_a for term in positive_terms)
            negative_a = any(normalize_legal_text(term) in text_a for term in negative_terms)
            positive_b = any(normalize_legal_text(term) in text_b for term in positive_terms)
            negative_b = any(normalize_legal_text(term) in text_b for term in negative_terms)
            if not ((positive_a and negative_b) or (negative_a and positive_b)):
                continue

            marker_a = str(citation_a["citation_marker"])
            marker_b = str(citation_b["citation_marker"])
            ordered_pair = tuple(sorted((marker_a, marker_b)))
            dedupe_key = (ordered_pair[0], ordered_pair[1], conflict_name)
            if dedupe_key in seen_pairs:
                continue
            seen_pairs.add(dedupe_key)
            conflicts.append(
                ConflictSignal(
                    marker_a=ordered_pair[0],
                    marker_b=ordered_pair[1],
                    reason=conflict_name,
                )
            )
    return conflicts


def _build_conflict_guidance(conflicts: list[ConflictSignal]) -> str:
    """Format conflict notes for prompts and deterministic overlays.

    Args:
        conflicts: Detected rule-based conflicts between citations.

    Returns:
        str: Arabic conflict guidance block, or an empty string.
    """
    if not conflicts:
        return ""
    lines = ["تم رصد تعارضات بين المصادر التالية ويجب التصريح بها بوضوح:"]
    for conflict in conflicts:
        lines.append(f"- يوجد تعارض بين {conflict.marker_a} و{conflict.marker_b} ({conflict.reason}).")
    return "\n".join(lines)


def _citation_is_supplementary_web(citation: dict) -> bool:
    """Return whether a citation is a non-authoritative web reference.

    Args:
        citation: Serialized citation payload.

    Returns:
        bool: ``True`` when the citation is a web source that may only provide
        supplementary context.
    """
    return citation.get("kind") == "web" and not bool(citation.get("can_support_authoritative_claims", False))


def _citation_support_level(citation: dict) -> str:
    """Return the normalized support-strength bucket for one citation.

    Args:
        citation: Serialized citation payload.

    Returns:
        str: Support bucket used for confidence and conflict handling.
    """
    if citation.get("kind") == "document":
        return "authoritative"
    if not citation.get("kind") and (
        citation.get("law_number")
        or citation.get("article_number")
        or citation.get("court")
        or citation.get("decision_number")
        or citation.get("can_support_authoritative_claims")
    ):
        return "authoritative"
    support_level = str(citation.get("support_level") or "").strip()
    if support_level:
        return support_level
    trust_tier = citation.get("trust_tier")
    if trust_tier == 1:
        return "authoritative"
    if trust_tier == 2:
        return "strong_secondary"
    if trust_tier == 3:
        return "informational"
    return "reference"


def _citation_support_label(citation: dict) -> str:
    """Return a human-readable support label for one citation.

    Args:
        citation: Serialized citation payload.

    Returns:
        str: Arabic support label used in prompts and rendered sources.
    """
    if citation.get("kind") == "document":
        return "مستند مرفوع"
    support_label = str(citation.get("support_label") or "").strip()
    if support_label:
        return support_label
    support_level = _citation_support_level(citation)
    if support_level == "authoritative":
        return "مصدر رسمي معتمد"
    if support_level == "strong_secondary":
        return "مرجع قانوني ثانوي قوي"
    if support_level == "informational":
        return "مرجع معلوماتي غير رسمي"
    return "مرجع دولي/مرجعي"


def _citation_basis_bucket(citation: dict) -> str:
    """Map one citation to the answer-basis bucket used for metadata.

    Args:
        citation: Serialized citation payload.

    Returns:
        str: One of ``official``, ``library``, ``supplementary``, or ``mixed``.
    """
    support_level = _citation_support_level(citation)
    if support_level == "authoritative":
        return "official"
    if support_level == "strong_secondary":
        return "library"
    return "supplementary"


def _answer_basis_from_citations(citations: list[dict]) -> str:
    """Infer the dominant answer basis from the selected citations.

    Args:
        citations: Serialized citations selected for the current answer.

    Returns:
        str: One of the persisted answer-basis buckets.
    """
    if not citations:
        return "mixed"
    buckets = {_citation_basis_bucket(citation) for citation in citations}
    if buckets == {"official"}:
        return "official"
    if buckets == {"library"}:
        return "library"
    if buckets == {"supplementary"}:
        return "supplementary"
    if buckets == {"official", "library"}:
        return "official"
    return "mixed"


def _is_strong_citation(citation: dict) -> bool:
    """Return whether a citation belongs to a strong authority class.

    Args:
        citation: Serialized citation payload.

    Returns:
        bool: ``True`` for uploaded documents and tier-1/tier-2 style sources.
    """
    return _citation_support_level(citation) in {"authoritative", "strong_secondary"}


def _derive_answer_confidence(
    citations: list[dict],
    *,
    hard_conflicts: bool = False,
    soft_conflicts: bool = False,
    insufficient: bool = False,
) -> str:
    """Infer the confidence bucket for the current answer.

    Args:
        citations: Serialized citations selected for the current answer.
        hard_conflicts: Whether unresolved strong-source conflicts exist.
        soft_conflicts: Whether weaker disagreements remain in the evidence.
        insufficient: Whether retrieval failed to provide responsive evidence.

    Returns:
        str: Confidence bucket persisted on the assistant message.
    """
    if insufficient or not citations:
        return "insufficient"
    if hard_conflicts:
        return "conflict"
    basis = _answer_basis_from_citations(citations)
    if basis == "official":
        return "medium" if soft_conflicts else "high"
    if basis == "library":
        return "low" if soft_conflicts else "medium"
    if basis == "supplementary":
        return "low"
    if _has_authoritative_support(citations):
        return "medium"
    return "low"


def _confidence_line(answer_confidence: str, answer_basis: str, *, soft_conflicts: bool = False) -> str:
    """Build the canonical confidence line rendered inside the answer.

    Args:
        answer_confidence: Internal confidence bucket.
        answer_basis: Internal answer-basis bucket.
        soft_conflicts: Whether weaker disagreements should be disclosed.

    Returns:
        str: One dashed Arabic line describing confidence and basis.
    """
    confidence_label = CONFIDENCE_LABELS.get(answer_confidence, "متوسطة")
    basis_label = ANSWER_BASIS_LABELS.get(answer_basis, "مختلط")
    if answer_confidence == "high":
        reason = "النتيجة مستندة إلى مصدر رسمي أو مستند مرفوع مع اتساق ظاهر بين الأدلة."
    elif answer_confidence == "medium":
        reason = "النتيجة مدعومة بمراجع قوية أو بمزيج من مصادر رسمية وثانوية دون تعارض حاسم."
    elif answer_confidence == "low":
        reason = "النتيجة إرشادية وليست نهائية لأن السند المتاح ثانوي أو تكميلي أكثر من كونه نصاً رسمياً مباشراً."
    elif answer_confidence == "conflict":
        reason = "المصادر القوية المتاحة تتعارض على النقطة القانونية نفسها، لذلك لا يمكن ترجيح نتيجة واحدة بأمان."
    else:
        reason = "الأدلة المتاحة لا تكفي لبناء إجابة قانونية يمكن الاعتماد عليها."
    if soft_conflicts and answer_confidence in {"medium", "low"}:
        reason += " توجد أيضاً اختلافات بين بعض المصادر الأضعف أو التفسيرية، لذا يلزم التعامل مع النتيجة بحذر."
    return f"- {confidence_label} ({basis_label}): {reason}"


def _citation_scope_label(citation: dict) -> str | None:
    """Return a human-readable label describing how a web page was grounded.

    Args:
        citation: Serialized citation payload.

    Returns:
        str | None: Arabic label for the grounding scope, when applicable.
    """
    if citation.get("kind") != "web":
        return None
    if citation.get("content_scope") == "compacted_full_page":
        return "تم ضغط الصفحة الطويلة للاستدلال"
    if citation.get("content_scope") == "full_page":
        return "تمت قراءة الصفحة كاملة"
    return None


def _has_authoritative_support(citations: list[dict]) -> bool:
    """Return whether a citation set includes authoritative support.

    Args:
        citations: Serialized citations selected for the current answer.

    Returns:
        bool: ``True`` when at least one citation is an uploaded document or an
        authoritative allowlisted web source.
    """
    return any(
        citation.get("kind") == "document"
        or _citation_support_level(citation) in {"authoritative", "strong_secondary"}
        for citation in citations
    )


def _build_sources_block(sources: list[dict]) -> str:
    """Format serialized sources into a structured evidence block.

    Args:
        sources: Serialized citations available to the assistant.

    Returns:
        str: Preformatted source block inserted into the system prompt.
    """
    lines: list[str] = []
    for source in sources:
        source_support_label = _citation_support_label(source)
        lines.append(f"مصدر {source['citation_marker']}")
        lines.append(f"العنوان: {source.get('title') or source.get('citation_label') or 'مصدر قانوني'}")
        lines.append(f"وصف الاستشهاد: {source.get('citation_label') or source.get('title') or source['citation_marker']}")
        if source.get("kind") == "web":
            if source.get("source_category_label"):
                lines.append(f"فئة المصدر: {source['source_category_label']}")
            if source.get("trust_tier") is not None:
                lines.append(f"مستوى الثقة: Tier {source['trust_tier']}")
            lines.append(f"طبيعة الاستناد: {source_support_label}")
            scope_label = _citation_scope_label(source)
            if scope_label:
                lines.append(f"نطاق القراءة: {scope_label}")
        if source.get("legal_branch"):
            lines.append(f"الفرع القانوني: {legal_branch_label(source['legal_branch'])}")
        if source.get("article_number"):
            lines.append(f"المادة: {source['article_number']}")
        if source.get("law_number"):
            law_line = f"القانون: {source['law_number']}"
            if source.get("law_year"):
                law_line += f" لسنة {source['law_year']}"
            lines.append(law_line)
        if source.get("court"):
            lines.append(f"الجهة القضائية: {source['court']}")
        if source.get("page"):
            lines.append(f"الصفحة: {source['page']}")
        if source.get("url"):
            lines.append(f"الرابط: {source['url']}")
        lines.append(f"النص الداعم: {_citation_analysis_text(source)}")
        lines.append("")
    return "\n".join(lines).strip()


def _build_system_prompt(sources: list[dict], legal_branch: str, conflicts: list[ConflictSignal] | None = None) -> str:
    """Assemble the Arabic legal-answer prompt with branch-aware evidence.

    Args:
        sources: Serialized citations available to the assistant.
        legal_branch: Normalized branch filter for the current turn.
        conflicts: Detected source conflicts for the current turn.

    Returns:
        str: System prompt instructing the model to answer with citations.
    """
    allowed_markers = ", ".join(source["citation_marker"] for source in sources)
    prompt = render_chat_system_prompt(
        sources_block=_build_sources_block(sources),
        legal_branch=legal_branch,
        answer_contract=_answer_contract(sources),
        allowed_markers=allowed_markers,
    )
    conflict_guidance = _build_conflict_guidance(conflicts or [])
    if conflict_guidance:
        prompt = (
            f"{prompt}\n\n{conflict_guidance}\n"
            "يجب أن تذكر وجود التعارض صراحة في الخلاصة ودرجة الثقة والأساس القانوني، وألا تقدم نتيجة قاطعة."
        )
    return prompt


def _build_json_generation_system_prompt(
    citations: list[dict],
    legal_branch: str,
    conflicts: list[ConflictSignal],
) -> str:
    """Build the system prompt for JSON-first grounded answer planning.

    Args:
        citations: Serialized citations available for the answer.
        legal_branch: Normalized branch filter for the current turn.
        conflicts: Detected source conflicts for the current turn.

    Returns:
        str: System prompt instructing the provider to output JSON only.
    """
    markers = ", ".join(citation["citation_marker"] for citation in citations[:8]) or "[1]"
    branch_label = legal_branch_label(legal_branch) if legal_branch != "all" else "جميع الفروع القانونية"
    lines = [
        "أنت مساعد قانوني مصري متخصص.",
        "مهمتك إعداد خطة جواب قانوني موجزة في صيغة JSON صالحة فقط، دون أي نص خارج JSON.",
        f"الفرع القانوني المطلوب: {branch_label}.",
        f"الاستشهادات المسموح بها فقط: {markers}.",
        "لا تستخدم أي أرقام استشهاد خارج القائمة المتاحة.",
        "أجب حتى لو كانت الأدلة المتاحة ثانوية أو تكميلية، لكن خفف درجة الثقة واذكر طبيعة المصدر بدقة.",
        "إذا كان المصدر الويبي غير رسمي أو مرجعياً فلا تصفه كمصدر رسمي أو نهائي.",
        "إذا كانت الأدلة غير كافية أو متعارضة فاذكر ذلك بوضوح داخل summary وconfidence وlegal_basis.",
        "البنية المطلوبة حرفيًا:",
        json.dumps(
            {
                "summary": ["سطر موجز ينتهي باستشهاد صحيح مثل [1]."],
                "confidence": "متوسطة (مكتبي): سطر عربي واحد يصف درجة الثقة وسببها بإيجاز.",
                "legal_basis": ["سطر يوضح الأساس القانوني وينتهي باستشهاد صحيح مثل [1]."],
                "source_indexes": [1],
                "notice": DISCLAIMER_TEXT,
            },
            ensure_ascii=False,
        ),
        "summary وlegal_basis يجب أن يكونا قائمتين من 1 إلى 3 أسطر.",
        "كل سطر في summary وlegal_basis يجب أن ينتهي باستشهاد صحيح.",
        "confidence يجب أن يكون سطراً عربياً واحداً يبدأ بإحدى الدرجات التالية: عالية، متوسطة، منخفضة، تعارض، غير كافية.",
        "notice يجب أن يكون جملة عربية واحدة قصيرة.",
    ]
    conflict_guidance = _build_conflict_guidance(conflicts)
    if conflict_guidance:
        lines.append(conflict_guidance)
        lines.append("يجب أن يتضمن confidence وأول سطر في summary وأول سطر في legal_basis إشارة صريحة إلى وجود التعارض.")
    return "\n".join(lines)


def _build_json_generation_user_prompt(query: str, citations: list[dict]) -> str:
    """Build the user prompt for JSON-first grounded answer planning.

    Args:
        query: Raw user question.
        citations: Serialized citations available for the answer.

    Returns:
        str: JSON-planning user prompt.
    """
    return (
        f"السؤال القانوني: {query}\n"
        "المصادر المتاحة فقط:\n"
        f"{_build_sources_block(citations)}\n\n"
        "أعد النتيجة في JSON فقط."
    )


def _extract_json_payload(text: str) -> dict[str, Any] | None:
    """Extract the first decodable JSON object from provider output.

    Args:
        text: Raw provider output.

    Returns:
        dict[str, Any] | None: Parsed JSON object when found.
    """
    stripped = text.strip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    match = JSON_OBJECT_RE.search(stripped)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _normalize_generated_lines(value: Any) -> list[str]:
    """Normalize model-generated payload fields into clean text lines.

    Args:
        value: Parsed JSON value.

    Returns:
        list[str]: Non-empty normalized lines.
    """
    if isinstance(value, str):
        candidates = value.splitlines()
    elif isinstance(value, list):
        candidates = [str(item) for item in value if str(item).strip()]
    else:
        return []
    lines = [re.sub(r"\s+", " ", item).strip() for item in candidates if str(item).strip()]
    # models sometimes echo a section heading ("الخلاصة") as the first line of a field
    return [line for line in lines if line and line.strip(" -:*#") not in LEGAL_RESPONSE_SECTIONS]


def _resolve_source_indexes(payload: dict[str, Any], citations: list[dict]) -> list[str]:
    """Resolve used citation markers from parsed payload fields.

    Args:
        payload: Parsed JSON payload returned by the provider.
        citations: Available citations for the answer.

    Returns:
        list[str]: Ordered citation markers to use in the final answer.
    """
    available_markers = [citation["citation_marker"] for citation in citations]
    source_indexes = payload.get("source_indexes")
    markers: list[str] = []
    if isinstance(source_indexes, list):
        for item in source_indexes:
            try:
                marker = f"[{int(item)}]"
            except (TypeError, ValueError):
                continue
            if marker in available_markers and marker not in markers:
                markers.append(marker)

    combined_text = "\n".join(
        _normalize_generated_lines(payload.get("summary"))
        + _normalize_generated_lines(payload.get("legal_basis"))
    )
    for marker in _citation_markers_from_text(combined_text, citations):
        if marker not in markers:
            markers.append(marker)

    return markers or available_markers[:1]


def _build_conflict_summary_lines(conflicts: list[ConflictSignal]) -> list[str]:
    """Build deterministic summary lines for detected source conflicts.

    Args:
        conflicts: Detected source conflicts.

    Returns:
        list[str]: Summary lines warning about source conflicts.
    """
    lines: list[str] = []
    for conflict in conflicts:
        lines.append(
            f"توجد حالة تعارض بين {conflict.marker_a} و{conflict.marker_b}، لذلك لا يجوز تبني نتيجة قانونية قاطعة قبل مراجعة المصدرين معًا."
        )
    return lines


def _build_conflict_basis_lines(conflicts: list[ConflictSignal]) -> list[str]:
    """Build deterministic legal-basis lines for detected conflicts.

    Args:
        conflicts: Detected source conflicts.

    Returns:
        list[str]: Legal-basis lines describing the conflicts.
    """
    lines: list[str] = []
    for conflict in conflicts:
        lines.append(
            f"يظهر التعارض في الدليلين {conflict.marker_a} و{conflict.marker_b} على النقطة القانونية نفسها ({conflict.reason})، لذلك يلزم عرض الخلاف صراحة وعدم الجزم بترجيح قاطع دون مراجعة إضافية."
        )
    return lines


def _render_structured_payload(
    payload: dict[str, Any],
    citations: list[dict],
    conflicts: list[ConflictSignal],
) -> str:
    """Render a parsed JSON answer plan into the final Arabic contract.

    Args:
        payload: Parsed JSON payload produced by the provider.
        citations: Available serialized citations.
        conflicts: Detected source conflicts for the current turn.

    Returns:
        str: Final answer rendered in the required legal sections.
    """
    markers = _resolve_source_indexes(payload, citations)
    summary_lines = _normalize_generated_lines(payload.get("summary"))
    confidence_lines = _normalize_generated_lines(payload.get("confidence"))
    legal_basis_lines = _normalize_generated_lines(payload.get("legal_basis"))

    if conflicts:
        conflict_summary = _build_conflict_summary_lines(conflicts)
        conflict_basis = _build_conflict_basis_lines(conflicts)
        summary_lines = conflict_summary + [line for line in summary_lines if line not in conflict_summary]
        legal_basis_lines = conflict_basis + [line for line in legal_basis_lines if line not in conflict_basis]
        if not confidence_lines:
            confidence_lines = ["تعارض (مختلط): توجد مصادر قوية متعارضة على النقطة القانونية نفسها."]
    elif not confidence_lines:
        confidence_lines = [
            _confidence_line(
                _derive_answer_confidence(citations),
                _answer_basis_from_citations(citations),
            ).lstrip("- ").strip()
        ]

    summary_body = _normalize_list_lines(_append_markers_to_lines("\n".join(summary_lines), markers))
    confidence_body = _normalize_list_lines("\n".join(confidence_lines[:1]))
    legal_basis_body = _normalize_list_lines(_append_markers_to_lines("\n".join(legal_basis_lines), markers))
    used_markers = _citation_markers_from_text(f"{summary_body}\n{legal_basis_body}", citations)
    sources_body = _rebuild_sources_section(citations, used_markers)

    raw_notice = " ".join(_normalize_generated_lines(payload.get("notice"))) or DISCLAIMER_TEXT
    if not DISCLAIMER_RE.search(raw_notice):
        raw_notice = f"{raw_notice} {DISCLAIMER_TEXT}".strip()

    if not summary_body or not confidence_body or not legal_basis_body or not sources_body:
        return ""

    return (
        "الخلاصة\n"
        f"{summary_body}\n\n"
        "درجة الثقة\n"
        f"{confidence_body}\n\n"
        "الأساس القانوني\n"
        f"{legal_basis_body}\n\n"
        "المصادر\n"
        f"{sources_body}\n\n"
        "تنبيه\n"
        f"{raw_notice}"
    ).strip()


def _attempt_structured_generation(
    query: str,
    legal_branch: str,
    citations: list[dict],
    conflicts: list[ConflictSignal],
    provider: object,
    model_key: str | None,
) -> tuple[str | None, str]:
    """Attempt JSON-first answer generation and render the final contract.

    Args:
        query: Raw user question.
        legal_branch: Normalized branch filter.
        citations: Available serialized citations.
        conflicts: Detected source conflicts for the current turn.
        provider: Provider client used for generation.
        model_key: Optional explicit model override.

    Returns:
        tuple[str | None, str]: Rendered answer when successful and the raw
        provider output used to derive it.
    """
    messages = [
        {
            "role": "system",
            "content": _build_json_generation_system_prompt(citations, legal_branch, conflicts),
        }
    ]
    messages.extend(_build_json_contract_example_messages())
    messages.append(
        {
            "role": "user",
            "content": _build_json_generation_user_prompt(query, citations),
        }
    )
    raw_output = provider.generate(
        messages=messages,
        model_key=model_key,
        temperature=0.0,
    )
    payload = _extract_json_payload(raw_output)
    if payload is None:
        return None, raw_output
    return _render_structured_payload(payload, citations, conflicts) or None, raw_output


def _repair_structured_generation(
    query: str,
    legal_branch: str,
    citations: list[dict],
    conflicts: list[ConflictSignal],
    provider: object,
    model_key: str | None,
    failed_output: str,
    reasons: list[str],
) -> str | None:
    """Ask the provider to repair an invalid structured output as JSON.

    Args:
        query: Raw user question.
        legal_branch: Normalized branch filter.
        citations: Available serialized citations.
        conflicts: Detected source conflicts for the current turn.
        provider: Provider client used for generation.
        model_key: Optional explicit model override.
        failed_output: Previous raw provider output or rendered answer.
        reasons: Reasons why the first attempt was rejected.

    Returns:
        str | None: Re-rendered answer when repair succeeds.
    """
    reasons_text = "، ".join(reasons) if reasons else "تعذر تحليل المخرجات السابقة"
    repair_user_prompt = (
        f"{_build_json_generation_user_prompt(query, citations)}\n\n"
        "أعد المحاولة في JSON فقط.\n"
        f"أسباب الرفض: {reasons_text}\n"
        "يجب أن تكون summary وlegal_basis قائمتين قصيرتين وكل سطر ينتهي باستشهاد صحيح.\n"
        "ويجب أن يحتوي confidence على سطر عربي واحد يذكر درجة الثقة وسببها بإيجاز.\n"
        "إذا وُجد تعارض بين المصادر فاذكره صراحة في confidence وأول سطر من summary وأول سطر من legal_basis.\n"
        "المخرجات المرفوضة:\n"
        f"{failed_output}"
    )
    raw_output = provider.generate(
        messages=[
            {
                "role": "system",
                "content": _build_json_generation_system_prompt(citations, legal_branch, conflicts),
            },
            {
                "role": "user",
                "content": repair_user_prompt,
            },
        ],
        model_key=model_key,
        temperature=0.0,
    )
    payload = _extract_json_payload(raw_output)
    if payload is None:
        return None
    return _render_structured_payload(payload, citations, conflicts) or None


def _extract_section_body(answer: str, section_name: str) -> str:
    """Extract one named section body from a structured legal answer.

    Args:
        answer: Full assistant answer.
        section_name: Arabic section heading to extract.

    Returns:
        str: Section body text, or an empty string when absent.
    """
    # the heading must be a whole line: the same word can appear inside other sections' text
    pattern = rf"^[ \t]*{re.escape(section_name)}[ \t]*:?[ \t]*$\n?(.*?)(?=\n[ \t]*(?:{'|'.join(map(re.escape, LEGAL_RESPONSE_SECTIONS))})[ \t]*:?[ \t]*$|\Z)"
    match = re.search(pattern, answer, flags=re.MULTILINE | re.DOTALL)
    return match.group(1).strip() if match else ""


def _clean_section_body(body: str) -> str:
    """Remove presentation noise while preserving legal content lines.

    Args:
        body: Extracted body text for one response section.

    Returns:
        str: Cleaned body text suitable for canonical reconstruction.
    """
    cleaned_lines: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or PRESENTATION_NOISE_RE.match(line):
            continue
        line = re.sub(r"^\*+\s*", "- ", line)
        line = re.sub(r"^•\s*", "- ", line)
        line = re.sub(r"\s+\*+$", "", line)
        line = line.strip()
        bare_line = line.lstrip("-*• ").strip()
        if any(re.fullmatch(rf"{re.escape(section)}(?:\s*\[\d+\])?", bare_line) for section in LEGAL_RESPONSE_SECTIONS):
            continue
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _normalize_list_lines(body: str) -> str:
    """Normalize section lines into a stable dashed-list format.

    Args:
        body: Cleaned section body.

    Returns:
        str: Body text with one dashed item per non-empty line.
    """
    normalized_lines: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not line.startswith("- "):
            line = f"- {line.lstrip('-*• ').strip()}"
        normalized_lines.append(line)
    return "\n".join(normalized_lines).strip()


def _normalize_heading_variants(answer: str) -> str:
    """Normalize markdown-styled section headings into the canonical format.

    Args:
        answer: Raw or partially structured assistant answer.

    Returns:
        str: Answer text with canonical section heading lines.
    """
    normalized = answer.strip()
    for section in LEGAL_RESPONSE_SECTIONS:
        pattern = re.compile(rf"(?im)^\s*(?:[#>*-]+\s*)?(?:\*+\s*)?{re.escape(section)}(?:\s*\*+)?\s*(?:[:：\-]+\s*)?")
        normalized = pattern.sub(f"{section}\n", normalized)
    return normalized.strip()


def _citation_markers_from_text(text: str, citations: list[dict]) -> list[str]:
    """Return citation markers that already appear in the supplied text.

    Args:
        text: Text to inspect for citation markers.
        citations: Available citations for the answer.

    Returns:
        list[str]: Markers in citation-order, or the first marker as fallback.
    """
    available_markers = [citation["citation_marker"] for citation in citations]
    found = [marker for marker in available_markers if marker in text]
    return found or available_markers[:1]


def _append_markers_to_lines(body: str, markers: list[str]) -> str:
    """Append citation markers to uncited lines while preserving cited lines.

    Args:
        body: Cleaned section body text.
        markers: Citation markers available for assignment.

    Returns:
        str: Section body where each non-empty line ends with a citation marker.
    """
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    if not lines:
        return ""
    if not markers:
        markers = ["[1]"]

    repaired_lines: list[str] = []
    for index, line in enumerate(lines):
        if CITATION_MARKER_RE.search(line):
            repaired_lines.append(line)
            continue
        marker = markers[min(index, len(markers) - 1)]
        repaired_lines.append(f"{line} {marker}".strip())
    return "\n".join(repaired_lines)


def _rebuild_sources_section(citations: list[dict], used_markers: list[str]) -> str:
    """Rebuild the sources section from the markers actually used in the answer.

    Args:
        citations: Available serialized citations.
        used_markers: Citation markers used in the substantive sections.

    Returns:
        str: Canonical sources section body.
    """
    marker_order = used_markers or [citation["citation_marker"] for citation in citations[: min(len(citations), 3)]]
    marker_set = set(marker_order)
    lines: list[str] = []
    for citation in citations:
        marker = citation["citation_marker"]
        if marker not in marker_set:
            continue
        source_line = f"- {marker} {citation.get('citation_label') or citation.get('title') or 'مصدر'}"
        support_label = _citation_support_label(citation)
        if citation.get("kind") == "web" and support_label:
            source_line = f"{source_line} - {support_label}"
        lines.append(source_line)
    return "\n".join(lines).strip()


def _coerce_answer_to_citation_contract(answer: str, citations: list[dict]) -> str:
    """Deterministically repair near-miss drafts into the citation contract.

    Args:
        answer: Structured answer that may still miss some citation details.
        citations: Available serialized citations.

    Returns:
        str: Repaired answer when section headings exist, else the input answer.
    """
    normalized = _normalize_heading_variants(answer)
    if not all(section in normalized for section in ("الخلاصة", "الأساس القانوني", "المصادر")):
        return answer

    summary_body = _clean_section_body(_extract_section_body(normalized, "الخلاصة"))
    confidence_body = _clean_section_body(_extract_section_body(normalized, "درجة الثقة"))
    legal_basis_body = _clean_section_body(_extract_section_body(normalized, "الأساس القانوني"))
    sources_body = _clean_section_body(_extract_section_body(normalized, "المصادر"))
    notice_body = _clean_section_body(_extract_section_body(normalized, "تنبيه"))

    summary_markers = _citation_markers_from_text(f"{legal_basis_body}\n{sources_body}", citations)
    legal_basis_markers = _citation_markers_from_text(f"{legal_basis_body}\n{sources_body}\n{summary_body}", citations)

    summary_body = _normalize_list_lines(_append_markers_to_lines(summary_body, summary_markers))
    if not confidence_body:
        confidence_body = _confidence_line(
            _derive_answer_confidence(citations),
            _answer_basis_from_citations(citations),
        )
    confidence_body = _normalize_list_lines(confidence_body)
    legal_basis_body = _normalize_list_lines(_append_markers_to_lines(legal_basis_body, legal_basis_markers))
    used_markers = _citation_markers_from_text(f"{summary_body}\n{legal_basis_body}", citations)
    sources_body = _rebuild_sources_section(citations, used_markers)

    notice = notice_body
    if not DISCLAIMER_RE.search(notice):
        notice = f"{notice}\n{DISCLAIMER_TEXT}".strip() if notice else DISCLAIMER_TEXT

    if not summary_body or not confidence_body or not legal_basis_body or not sources_body:
        return answer

    return (
        "الخلاصة\n"
        f"{summary_body}\n\n"
        "درجة الثقة\n"
        f"{confidence_body}\n\n"
        "الأساس القانوني\n"
        f"{legal_basis_body}\n\n"
        "المصادر\n"
        f"{sources_body}\n\n"
        "تنبيه\n"
        f"{notice}"
    ).strip()


def _overlay_confidence_section(
    answer: str,
    answer_confidence: str,
    answer_basis: str,
    *,
    soft_conflicts: bool = False,
) -> str:
    """Replace the confidence section with the backend-computed confidence line.

    Args:
        answer: Structured answer after canonicalization.
        answer_confidence: Backend-derived confidence bucket.
        answer_basis: Backend-derived answer-basis bucket.
        soft_conflicts: Whether weaker disagreements should be disclosed.

    Returns:
        str: Answer with a normalized confidence section.
    """
    normalized = _normalize_heading_variants(answer)
    if not all(section in normalized for section in ("الخلاصة", "الأساس القانوني", "المصادر")):
        return answer

    summary_body = _clean_section_body(_extract_section_body(normalized, "الخلاصة"))
    legal_basis_body = _clean_section_body(_extract_section_body(normalized, "الأساس القانوني"))
    sources_body = _clean_section_body(_extract_section_body(normalized, "المصادر"))
    notice_body = _clean_section_body(_extract_section_body(normalized, "تنبيه"))
    confidence_body = _normalize_list_lines(
        _confidence_line(answer_confidence, answer_basis, soft_conflicts=soft_conflicts)
    )
    notice = notice_body
    if not DISCLAIMER_RE.search(notice):
        notice = f"{notice}\n{DISCLAIMER_TEXT}".strip() if notice else DISCLAIMER_TEXT
    if not summary_body or not legal_basis_body or not sources_body:
        return answer

    return (
        "الخلاصة\n"
        f"{_normalize_list_lines(summary_body)}\n\n"
        "درجة الثقة\n"
        f"{confidence_body}\n\n"
        "الأساس القانوني\n"
        f"{_normalize_list_lines(legal_basis_body)}\n\n"
        "المصادر\n"
        f"{_normalize_list_lines(sources_body)}\n\n"
        "تنبيه\n"
        f"{notice}"
    ).strip()


def _salvage_unsectioned_answer(answer: str, citations: list[dict]) -> str:
    """Convert a cited but unsectioned draft into the required final format.

    Args:
        answer: Raw provider answer before section normalization.
        citations: Serialized citations available for the answer.

    Returns:
        str: Structured answer when the draft can be salvaged deterministically,
        otherwise the original answer.
    """
    if not citations:
        return answer

    normalized = _normalize_heading_variants(answer)
    if any(section in normalized for section in LEGAL_RESPONSE_SECTIONS):
        return answer

    cleaned_lines: list[str] = []
    notice_lines: list[str] = []
    for raw_line in normalized.splitlines():
        line = raw_line.strip()
        if not line or PRESENTATION_NOISE_RE.match(line):
            continue
        if DISCLAIMER_RE.search(line):
            notice_lines.append(line.lstrip("-*• ").strip())
            continue
        if not line.startswith("- "):
            line = f"- {line.lstrip('-*• ').strip()}"
        if CITATION_MARKER_RE.search(line):
            cleaned_lines.append(line)

    if not cleaned_lines:
        return answer

    summary_count = min(3, max(1, len(cleaned_lines) // 2))
    summary_lines = cleaned_lines[:summary_count]
    basis_lines = cleaned_lines[summary_count:] or cleaned_lines[: min(len(cleaned_lines), 3)]
    summary_body = _normalize_list_lines("\n".join(summary_lines))
    confidence_body = _normalize_list_lines(
        _confidence_line(
            _derive_answer_confidence(citations),
            _answer_basis_from_citations(citations),
        )
    )
    legal_basis_body = _normalize_list_lines("\n".join(basis_lines))
    used_markers = _citation_markers_from_text(f"{summary_body}\n{legal_basis_body}", citations)
    sources_body = _rebuild_sources_section(citations, used_markers)
    notice = notice_lines[0] if notice_lines else DISCLAIMER_TEXT
    if not DISCLAIMER_RE.search(notice):
        notice = f"{notice}\n{DISCLAIMER_TEXT}".strip()

    return (
        "الخلاصة\n"
        f"{summary_body}\n\n"
        "درجة الثقة\n"
        f"{confidence_body}\n\n"
        "الأساس القانوني\n"
        f"{legal_basis_body}\n\n"
        "المصادر\n"
        f"{sources_body}\n\n"
        "تنبيه\n"
        f"{notice}"
    ).strip()


def _canonicalize_structured_answer(answer: str) -> str:
    """Rebuild a structured answer into the exact required section order.

    Args:
        answer: Raw or partially normalized model output.

    Returns:
        str: Canonical answer when the required sections are present, else ``""``.
    """
    normalized = _normalize_heading_variants(answer)
    if not all(section in normalized for section in ("الخلاصة", "الأساس القانوني", "المصادر")):
        return ""

    section_bodies = {
        section: _clean_section_body(_extract_section_body(normalized, section))
        for section in LEGAL_RESPONSE_SECTIONS
    }
    if not section_bodies["الخلاصة"] or not section_bodies["الأساس القانوني"] or not section_bodies["المصادر"]:
        return ""

    section_bodies["الخلاصة"] = _normalize_list_lines(section_bodies["الخلاصة"])
    if not section_bodies["درجة الثقة"]:
        section_bodies["درجة الثقة"] = _normalize_list_lines(_confidence_line("medium", "mixed"))
    else:
        section_bodies["درجة الثقة"] = _normalize_list_lines(section_bodies["درجة الثقة"])
    section_bodies["الأساس القانوني"] = _normalize_list_lines(section_bodies["الأساس القانوني"])
    section_bodies["المصادر"] = _normalize_list_lines(section_bodies["المصادر"])

    notice = section_bodies["تنبيه"]
    if not DISCLAIMER_RE.search(notice):
        notice = f"{notice}\n{DISCLAIMER_TEXT}".strip() if notice else DISCLAIMER_TEXT

    return (
        "الخلاصة\n"
        f"{section_bodies['الخلاصة']}\n\n"
        "درجة الثقة\n"
        f"{section_bodies['درجة الثقة']}\n\n"
        "الأساس القانوني\n"
        f"{section_bodies['الأساس القانوني']}\n\n"
        "المصادر\n"
        f"{section_bodies['المصادر']}\n\n"
        "تنبيه\n"
        f"{notice}"
    ).strip()


def _build_insufficient_evidence_answer(legal_branch: str) -> str:
    """Build the refusal used when retrieval produced no authoritative evidence.

    Args:
        legal_branch: Normalized branch filter for the current turn.

    Returns:
        str: Structured Arabic refusal with the required sections.
    """
    branch_context = (
        f"ضمن فرع {legal_branch_label(legal_branch)}"
        if legal_branch != "all"
        else "ضمن الفروع القانونية المتاحة"
    )
    return (
        "الخلاصة\n"
        f"لا أستطيع تقديم إجابة قانونية موثوقة {branch_context} لأن المصادر المتاحة لا تكفي لبناء رد مستند إلى مرجع رسمي أو مستند مرفوع.\n\n"
        "درجة الثقة\n"
        + _confidence_line("insufficient", "mixed")
        + "\n\n"
        "الأساس القانوني\n"
        "تعذر العثور على مواد أو أحكام أو نصوص رسمية كافية تدعم إجابة دقيقة بدرجة تسمح بالاعتماد عليها.\n\n"
        "المصادر\n"
        "لا توجد مصادر موثوقة كافية يمكن الاستناد إليها في هذه الإجابة.\n\n"
        "تنبيه\n"
        f"{DISCLAIMER_TEXT}"
    )


def _build_supplementary_only_answer(
    query: str,
    legal_branch: str,
    citations: list[dict],
) -> str:
    """Build a cautious informative answer when only supplementary web sources exist.

    Args:
        query: Raw user legal question.
        legal_branch: Normalized branch filter for the current turn.
        citations: Serialized supplementary citations selected for the answer.

    Returns:
        str: Structured Arabic answer that stays informative without treating
        supplementary web references as definitive legal authority.
    """
    branch_context = (
        f"ضمن فرع {legal_branch_label(legal_branch)}"
        if legal_branch != "all"
        else "ضمن الفروع القانونية المتاحة"
    )
    used_markers = [citation["citation_marker"] for citation in citations]
    sources_body = _rebuild_sources_section(citations, used_markers)
    summary_lines = [
        f"- يمكن تقديم إفادة أولية عن السؤال '{query}' {branch_context} استناداً إلى مراجع تفسيرية أو استشارية، لكن النتيجة تظل غير نهائية لغياب النص الرسمي أو المستند المرفوع المباشر."
    ]
    basis_lines = [
        "- المصادر الويبية المتاحة تساعد في الفهم العملي الأولي وتوضيح الاتجاه الغالب، لكنها لا ترقى وحدها إلى سند قانوني رسمي قاطع."
    ]
    for citation in citations[:3]:
        excerpt = _citation_display_excerpt(citation, max_chars=260)
        basis_lines.append(
            f"- {citation['citation_marker']} {citation.get('citation_label') or citation.get('title') or 'مصدر'}: {excerpt} ({_citation_support_label(citation)})."
        )
    return (
        "الخلاصة\n"
        + "\n".join(summary_lines)
        + "\n\nدرجة الثقة\n"
        + _confidence_line("low", "supplementary")
        + "\n\nالأساس القانوني\n"
        + "\n".join(basis_lines)
        + "\n\nالمصادر\n"
        + sources_body
        + "\n\nتنبيه\n"
        + f"{DISCLAIMER_TEXT}"
    ).strip()


def _ensure_legal_sections(answer: str) -> str:
    """Force responses to follow the chat contract's required sections.

    Args:
        answer: Raw model output.

    Returns:
        str: Normalized answer containing the required legal sections.
    """
    canonical = _canonicalize_structured_answer(answer)
    if canonical:
        return canonical

    normalized = _normalize_heading_variants(answer)
    if not DISCLAIMER_RE.search(normalized):
        normalized = f"{normalized}\n\nتنبيه\n{DISCLAIMER_TEXT}".strip()

    return (
        f"الخلاصة\n{normalized}\n\n"
        f"درجة الثقة\n{_confidence_line('medium', 'mixed')}\n\n"
        "الأساس القانوني\nتعذر على النموذج تنسيق الأساس القانوني بالكامل، لكن الإجابة أعلاه مبنية فقط على المصادر المرفقة.\n\n"
        "المصادر\nراجع الاستشهادات المدرجة في الرد والمصادر المرفقة.\n\n"
        f"تنبيه\n{DISCLAIMER_TEXT}"
    )


def _substantive_citations_from_answer(answer: str, citations: list[dict]) -> list[dict]:
    """Return citations referenced in the substantive answer sections.

    Args:
        answer: Structured assistant answer after normalization.
        citations: Serialized citations attached to the answer.

    Returns:
        list[dict]: Citations referenced in ``الخلاصة`` or ``الأساس القانوني``.
    """
    substantive_text = "\n".join(
        [
            _extract_section_body(answer, "الخلاصة"),
            _extract_section_body(answer, "الأساس القانوني"),
        ]
    )
    used_indexes = {
        int(match.group(1))
        for match in CITATION_MARKER_RE.finditer(substantive_text)
    }
    return [citation for citation in citations if citation["index"] in used_indexes]


def _sources_line_for_marker(sources_body: str, marker: str) -> str:
    """Return the line from the sources section that corresponds to one marker.

    Args:
        sources_body: Rendered ``المصادر`` section body.
        marker: Citation marker such as ``[1]``.

    Returns:
        str: Matching source line, or an empty string when absent.
    """
    for line in sources_body.splitlines():
        if marker in line:
            return line
    return ""


def _validate_grounded_answer(
    answer: str,
    citations: list[dict],
    legal_branch: str,
    conflicts: list[ConflictSignal] | None = None,
) -> tuple[bool, list[str]]:
    """Validate that the generated answer is grounded in the provided citations.

    Args:
        answer: Structured assistant answer after normalization.
        citations: Serialized citations attached to the answer.
        legal_branch: Normalized branch filter for the current turn.
        conflicts: Detected source conflicts for the current turn.

    Returns:
        tuple[bool, list[str]]: Validation result and human-readable failure reasons.
    """
    reasons: list[str] = []
    if not citations:
        reasons.append("missing_sources")
        return False, reasons

    valid_indexes = {citation["index"] for citation in citations}
    cited_indexes = [int(match.group(1)) for match in CITATION_MARKER_RE.finditer(answer)]
    if not cited_indexes:
        reasons.append("missing_citations")
    invalid_indexes = sorted({index for index in cited_indexes if index not in valid_indexes})
    if invalid_indexes:
        reasons.append(f"invalid_citations:{','.join(str(index) for index in invalid_indexes)}")

    for section_name in ("الخلاصة", "الأساس القانوني"):
        section_body = _extract_section_body(answer, section_name)
        if not section_body:
            reasons.append(f"missing_section:{section_name}")
            continue
        if not CITATION_MARKER_RE.search(section_body):
            reasons.append(f"uncited_section:{section_name}")

    confidence_body = _extract_section_body(answer, "درجة الثقة")
    if not confidence_body:
        reasons.append("missing_section:درجة الثقة")
    elif not CONFIDENCE_SECTION_RE.search(confidence_body):
        reasons.append("invalid_confidence_section")

    sources_body = _extract_section_body(answer, "المصادر")
    if not sources_body:
        reasons.append("missing_sources_section")
    elif not CITATION_MARKER_RE.search(sources_body):
        reasons.append("uncited_sources_section")

    substantive_citations = _substantive_citations_from_answer(answer, citations)
    supplementary_citations = [
        citation
        for citation in substantive_citations
        if _citation_is_supplementary_web(citation)
    ]
    for citation in supplementary_citations:
        source_line = _sources_line_for_marker(sources_body, citation["citation_marker"])
        support_label = _citation_support_label(citation)
        if support_label not in source_line:
            reasons.append(f"unlabeled_supplementary_source:{citation['index']}")
        if "رسمي" in source_line and support_label != "مصدر رسمي معتمد":
            reasons.append(f"misleading_source_label:{citation['index']}")

    if supplementary_citations and not _has_authoritative_support(substantive_citations):
        if "عالية" in confidence_body:
            reasons.append("overstated_confidence")

    if DISCLAIMER_TEXT not in answer:
        reasons.append("missing_disclaimer")

    if conflicts and not CONFLICT_NOTICE_RE.search(answer):
        reasons.append("missing_conflict_notice")

    if legal_branch != "all":
        mismatched = [
            citation["index"]
            for citation in citations
            if citation.get("kind") == "document"
            and citation.get("legal_branch")
            and citation["legal_branch"] not in {legal_branch, "general"}
        ]
        if mismatched:
            reasons.append(f"branch_mismatch:{','.join(str(index) for index in mismatched)}")

    return not reasons, reasons


def _build_repair_user_prompt(query: str, draft_answer: str, citations: list[dict], legal_branch: str, reasons: list[str]) -> str:
    """Build the rewrite prompt used when the first draft fails validation.

    Args:
        query: Raw user query.
        draft_answer: Initial model draft that failed validation.
        citations: Serialized citations available for the answer.
        legal_branch: Normalized branch filter for the current turn.
        reasons: Validation failure reasons.

    Returns:
        str: Arabic repair instruction sent back to the model.
    """
    reasons_text = "، ".join(reasons) if reasons else "تنسيق أو استشهاد غير كاف"
    return (
        "أعد كتابة مسودة جواب قانوني لتصبح صالحة نهائياً للنشر.\n"
        f"السؤال: {query}\n"
        f"الفرع القانوني المطلوب: {legal_branch_label(legal_branch) if legal_branch != 'all' else 'جميع الفروع'}\n"
        f"أسباب رفض المسودة الأولى: {reasons_text}\n"
        "لا تضف أي معلومة جديدة من خارج المصادر المرفقة. لا تستخدم Markdown أو خطوط فاصلة أو عناوين إضافية.\n"
        "كل سطر في الخلاصة والأساس القانوني يجب أن يحتوي على استشهاد صحيح من القائمة المتاحة.\n"
        "اكتب الرد النهائي فقط وفق القالب التالي:\n"
        f"{_answer_contract(citations)}\n\n"
        "المصادر المتاحة لك:\n"
        f"{_build_sources_block(citations)}\n\n"
        "المسودة المرفوضة:\n"
        f"{draft_answer}"
    )


def _repair_invalid_answer(
    query: str,
    legal_branch: str,
    citations: list[dict],
    draft_answer: str,
    reasons: list[str],
    provider: object,
    model_key: str | None,
) -> str:
    """Ask the model to rewrite an invalid draft into the required contract.

    Args:
        query: Raw user query.
        legal_branch: Normalized branch filter for the current turn.
        citations: Serialized citations available for the answer.
        draft_answer: Initial model draft that failed validation.
        reasons: Validation failure reasons.
        provider: Provider client used for text generation.
        model_key: Optional explicit model override.

    Returns:
        str: Rewritten answer draft returned by the provider.
    """
    repair_system_prompt = (
        "أنت محرر قانوني عربي دقيق. مهمتك إصلاح مسودة الجواب فقط بحيث تلتزم حرفياً بالقالب المطلوب "
        "وبالاستشهادات المتاحة، من دون إدخال أي معلومة من خارج النصوص المرفقة."
    )
    repair_user_prompt = _build_repair_user_prompt(query, draft_answer, citations, legal_branch, reasons)
    return provider.generate(
        messages=[
            {"role": "system", "content": repair_system_prompt},
            {"role": "user", "content": repair_user_prompt},
        ],
        model_key=model_key,
        temperature=0.0,
    )


def _build_scaffold_regeneration_prompt(
    query: str,
    legal_branch: str,
    citations: list[dict],
    reasons: list[str],
) -> str:
    """Build a fresh-from-scratch regeneration prompt for strict providers.

    Args:
        query: Raw user query.
        legal_branch: Normalized branch filter for the current turn.
        citations: Serialized citations available to the answer.
        reasons: Validation reasons from earlier failed attempts.

    Returns:
        str: Reset prompt that asks the model to fill the final template only.
    """
    branch_label = legal_branch_label(legal_branch) if legal_branch != "all" else "جميع الفروع القانونية"
    reasons_text = "، ".join(reasons) if reasons else "فشل سابق في الالتزام بالقالب"
    markers = ", ".join(citation["citation_marker"] for citation in citations[:8]) or "[1]"
    return (
        "أعد إنشاء الجواب من الصفر. تجاهل تمامًا أي مسودة سابقة ولا تشرح خطواتك.\n"
        f"السؤال القانوني: {query}\n"
        f"الفرع القانوني المطلوب: {branch_label}\n"
        f"أسباب فشل المحاولات السابقة: {reasons_text}\n"
        f"الاستشهادات المسموح بها فقط: {markers}\n\n"
        "المصادر المتاحة:\n"
        f"{_build_sources_block(citations)}\n\n"
        "اكتب الرد النهائي فقط وفق هذا القالب الحرفي، وبحد أقصى ثلاث نقاط في كل من الخلاصة والأساس القانوني:\n"
        f"{_answer_contract(citations)}"
    )


def _regenerate_answer_from_scaffold(
    query: str,
    legal_branch: str,
    citations: list[dict],
    reasons: list[str],
    provider: object,
    model_key: str | None,
) -> str:
    """Request a clean answer regeneration using an exact final scaffold.

    Args:
        query: Raw user query.
        legal_branch: Normalized branch filter for the current turn.
        citations: Serialized citations available for the answer.
        reasons: Validation reasons from previous failed attempts.
        provider: Provider client used for generation.
        model_key: Optional explicit model override.

    Returns:
        str: Freshly generated answer draft.
    """
    system_prompt = (
        "أنت محرر قانوني عربي شديد الانضباط. اكتب الرد النهائي فقط، والتزم حرفيًا بالعناوين الخمسة "
        "وبالاستشهادات المسموح بها، ولا تضف أي تمهيد أو شرح أو Markdown."
    )
    user_prompt = _build_scaffold_regeneration_prompt(query, legal_branch, citations, reasons)
    return provider.generate(
        messages=[
            {"role": "system", "content": system_prompt},
            * _build_contract_example_messages(),
            {"role": "user", "content": user_prompt},
        ],
        model_key=model_key,
        temperature=0.0,
    )


def _build_grounded_fallback_response(
    query: str,
    citations: list[dict],
    legal_branch: str,
    reasons: list[str],
    conflicts: list[ConflictSignal] | None = None,
) -> str:
    """Build a deterministic grounded response when model output fails validation.

    Args:
        query: Raw user query.
        citations: Serialized citations available for the answer.
        legal_branch: Normalized branch filter for the current turn.
        reasons: Validation failure reasons.
        conflicts: Detected source conflicts for the current turn.

    Returns:
        str: Structured Arabic response grounded directly in the citations.
    """
    branch_context = (
        f"في فرع {legal_branch_label(legal_branch)}"
        if legal_branch != "all"
        else "في النطاق القانوني المتاح"
    )
    top_citations = citations[: min(len(citations), 4)]
    answer_basis = _answer_basis_from_citations(top_citations)
    answer_confidence = _derive_answer_confidence(top_citations, soft_conflicts=bool(conflicts))
    summary_points = [
        f"- يتصل السؤال '{query}' بالمصادر المتاحة {branch_context}، لكن الصياغة التوليدية لم تستوف شروط الاستشهاد الصريح؛ لذلك أقدّم خلاصة حذرة مبنية مباشرة على المراجع التالية."
    ]
    legal_basis_points: list[str] = []
    source_lines: list[str] = []

    if conflicts:
        summary_points.extend(
            f"- توجد حالة تعارض بين {conflict.marker_a} و{conflict.marker_b}، لذلك لا يمكن تقديم نتيجة قانونية قاطعة قبل مراجعة المصدرين معًا."
            for conflict in conflicts
        )
        legal_basis_points.extend(
            f"- رُصد تعارض بين {conflict.marker_a} و{conflict.marker_b} ({conflict.reason}) على النقطة القانونية محل السؤال."
            for conflict in conflicts
        )

    for citation in top_citations:
        marker = citation["citation_marker"]
        excerpt = _citation_display_excerpt(citation, max_chars=320)
        label_parts = [citation.get("citation_label") or citation.get("title") or marker]
        if citation.get("article_number"):
            label_parts.append(f"مادة {citation['article_number']}")
        if citation.get("page"):
            label_parts.append(f"صفحة {citation['page']}")
        summary_points.append(f"- تشير {marker} إلى مرجع مباشر يمكن الرجوع إليه قبل تبني أي استنتاج نهائي.")
        legal_basis_points.append(f"- {marker} {' | '.join(str(item) for item in label_parts if item)}: {excerpt}")
        source_lines.append(
            f"- {marker} {citation.get('citation_label') or citation.get('title') or 'مصدر'}"
            + (f" - {citation['source_url']}" if citation.get("source_url") else "")
        )

    if not top_citations:
        return _build_insufficient_evidence_answer(legal_branch)

    reasons_text = "، ".join(reasons) if reasons else "تعذر اعتماد الصياغة المولدة كما هي"
    return (
        "الخلاصة\n"
        + "\n".join(summary_points)
        + "\n\nدرجة الثقة\n"
        + _confidence_line(answer_confidence, answer_basis, soft_conflicts=bool(conflicts))
        + "\n\nالأساس القانوني\n"
        + "\n".join(legal_basis_points)
        + "\n\nالمصادر\n"
        + "\n".join(source_lines)
        + f"\n\nتنبيه\nتم استخدام هذا الرد الاحتياطي لأن الإجابة المولدة آلياً لم تحقق شروط التوثيق الكامل ({reasons_text}). {DISCLAIMER_TEXT}"
    )


def _can_retry_from_scaffold(reasons: list[str]) -> bool:
    """Return whether a failed answer can benefit from scaffold regeneration.

    Args:
        reasons: Validation reasons produced for a failed answer.

    Returns:
        bool: ``True`` when the failure is structural/citation-related rather
        than a branch-selection issue.
    """
    return not any(reason.startswith("branch_mismatch") for reason in reasons)


def _resolved_generation_provider_name(selected_provider_name: str, selected_provider: object) -> str:
    """Return the provider label that actually handled generation.

    Args:
        selected_provider_name: Initially selected provider name.
        selected_provider: Provider instance or fallback wrapper.

    Returns:
        str: Active provider name after any fallback behavior.
    """
    return str(getattr(selected_provider, "active_provider_name", selected_provider_name))


def _resolved_generation_model_key(selected_provider: object, requested_model_key: str | None) -> str | None:
    """Return the concrete model key used after any provider fallback.

    Args:
        selected_provider: Provider instance or fallback wrapper.
        requested_model_key: Requested model override from the chat request.

    Returns:
        str | None: Actual model key used for the winning provider.
    """
    return getattr(selected_provider, "active_model_key", requested_model_key)


async def prepare_answer(
    db: Session,
    body: ChatStreamRequest,
    provider_manager: ProviderManager,
    app_settings: Settings | None = None,
) -> tuple[Conversation, str, list[dict], str, str | None, str, str]:
    """Retrieve evidence and generate the final grounded legal answer.

    Args:
        db: Request-scoped database session.
        body: Validated chat request payload.
        provider_manager: Provider resolver for chat, embedding, and vision.
        app_settings: Optional settings override used mainly in tests.

    Returns:
        tuple[Conversation, str, list[dict], str, str | None, str, str]:
        Conversation row, final answer text, serialized citations, provider
        name, model key, answer confidence, and answer basis.
    """
    config = app_settings or settings
    legal_branch = normalize_branch_filter(body.legal_branch)
    conversation = get_or_create_conversation(db, body.conversation_id, body.message)

    selected_provider_name, selected_provider = provider_manager.resolve_generation_provider(
        None if body.provider == "auto" else body.provider
    )
    local_sources: list[SourceEvidence] = []
    if body.retrieval_mode in {"hybrid", "documents"}:
        local_sources = retrieve_local_sources(
            db=db,
            query=body.message,
            provider_manager=provider_manager,
            legal_branch=legal_branch,
            app_settings=config,
        )

    web_sources: list[SourceEvidence] = []
    if body.retrieval_mode == "web":
        web_sources = await retrieve_web_sources(
            db=db,
            query=body.message,
            provider_manager=provider_manager,
            legal_branch=legal_branch,
            app_settings=config,
        )
    elif body.retrieval_mode == "hybrid" and len(local_sources) < 3:
        web_sources = await retrieve_web_sources(
            db=db,
            query=body.message,
            provider_manager=provider_manager,
            legal_branch=legal_branch,
            app_settings=config,
        )

    ordered_sources = local_sources + web_sources
    serialized_sources = [_serialize_source(source, index) for index, source in enumerate(ordered_sources, start=1)]
    if not serialized_sources:
        answer = _build_insufficient_evidence_answer(legal_branch)
        return conversation, answer, [], selected_provider_name, body.model_key, "insufficient", "mixed"

    answer_basis = _answer_basis_from_citations(serialized_sources)
    authority_conflicts = _detect_authority_conflicts(serialized_sources)
    if authority_conflicts:
        answer = _build_conflict_response(body.message, legal_branch, authority_conflicts, serialized_sources)
        return conversation, answer, serialized_sources, selected_provider_name, body.model_key, "conflict", answer_basis

    hard_conflict_pairs = {
        tuple(sorted(conflict["markers"]))
        for conflict in authority_conflicts
    }
    signal_conflicts = [
        conflict
        for conflict in _detect_source_conflicts(serialized_sources)
        if tuple(sorted((conflict.marker_a, conflict.marker_b))) not in hard_conflict_pairs
    ]
    derived_confidence = _derive_answer_confidence(
        serialized_sources,
        soft_conflicts=bool(signal_conflicts),
    )

    structured_answer, _structured_raw_output = _attempt_structured_generation(
        query=body.message,
        legal_branch=legal_branch,
        citations=serialized_sources,
        conflicts=[],
        provider=selected_provider,
        model_key=body.model_key,
    )
    if structured_answer:
        structured_answer = _ensure_legal_sections(structured_answer)
        structured_answer = _coerce_answer_to_citation_contract(structured_answer, serialized_sources)
        structured_answer = _overlay_confidence_section(
            structured_answer,
            derived_confidence,
            answer_basis,
            soft_conflicts=bool(signal_conflicts),
        )
        structured_valid, structured_reasons = _validate_grounded_answer(
            structured_answer,
            serialized_sources,
            legal_branch,
        )
        if structured_valid:
            return (
                conversation,
                structured_answer,
                serialized_sources,
                _resolved_generation_provider_name(selected_provider_name, selected_provider),
                _resolved_generation_model_key(selected_provider, body.model_key),
                derived_confidence,
                answer_basis,
            )

        repaired_structured_answer = _repair_structured_generation(
            query=body.message,
            legal_branch=legal_branch,
            citations=serialized_sources,
            conflicts=[],
            provider=selected_provider,
            model_key=body.model_key,
            failed_output=structured_answer,
            reasons=structured_reasons,
        )
        if repaired_structured_answer:
            repaired_structured_answer = _ensure_legal_sections(repaired_structured_answer)
            repaired_structured_answer = _coerce_answer_to_citation_contract(
                repaired_structured_answer,
                serialized_sources,
            )
            repaired_structured_answer = _overlay_confidence_section(
                repaired_structured_answer,
                derived_confidence,
                answer_basis,
                soft_conflicts=bool(signal_conflicts),
            )
            repaired_structured_valid, _ = _validate_grounded_answer(
                repaired_structured_answer,
                serialized_sources,
                legal_branch,
            )
            if repaired_structured_valid:
                return (
                    conversation,
                    repaired_structured_answer,
                    serialized_sources,
                    _resolved_generation_provider_name(selected_provider_name, selected_provider),
                    _resolved_generation_model_key(selected_provider, body.model_key),
                    derived_confidence,
                    answer_basis,
                )
    else:
        structured_reasons = ["invalid_structured_output"]

    history_stmt = (
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.asc())
        .limit(12)
    )
    history = db.scalars(history_stmt).all()
    system_prompt = _build_system_prompt(serialized_sources, legal_branch)
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(_build_contract_example_messages())
    for item in history:
        messages.append({"role": item.role, "content": item.content})
    messages.append(
        {
            "role": "user",
            "content": _build_generation_user_prompt(body.message, legal_branch, serialized_sources),
        }
    )

    answer = selected_provider.generate(
        messages=messages,
        model_key=body.model_key,
        temperature=0.0,
    )
    answer = _salvage_unsectioned_answer(answer, serialized_sources)
    answer = _ensure_legal_sections(answer)
    answer = _coerce_answer_to_citation_contract(answer, serialized_sources)
    answer = _overlay_confidence_section(
        answer,
        derived_confidence,
        answer_basis,
        soft_conflicts=bool(signal_conflicts),
    )
    is_valid, reasons = _validate_grounded_answer(answer, serialized_sources, legal_branch)

    if not is_valid:
        repaired_answer = _repair_invalid_answer(
            query=body.message,
            legal_branch=legal_branch,
            citations=serialized_sources,
            draft_answer=answer,
            reasons=reasons,
            provider=selected_provider,
            model_key=body.model_key,
        )
        repaired_answer = _salvage_unsectioned_answer(repaired_answer, serialized_sources)
        repaired_answer = _ensure_legal_sections(repaired_answer)
        repaired_answer = _coerce_answer_to_citation_contract(repaired_answer, serialized_sources)
        repaired_answer = _overlay_confidence_section(
            repaired_answer,
            derived_confidence,
            answer_basis,
            soft_conflicts=bool(signal_conflicts),
        )
        repaired_valid, repaired_reasons = _validate_grounded_answer(repaired_answer, serialized_sources, legal_branch)
        if repaired_valid:
            return (
                conversation,
                repaired_answer,
                serialized_sources,
                _resolved_generation_provider_name(selected_provider_name, selected_provider),
                _resolved_generation_model_key(selected_provider, body.model_key),
                derived_confidence,
                answer_basis,
            )
        if _can_retry_from_scaffold(repaired_reasons):
            scaffold_answer = _regenerate_answer_from_scaffold(
                query=body.message,
                legal_branch=legal_branch,
                citations=serialized_sources,
                reasons=structured_reasons + repaired_reasons,
                provider=selected_provider,
                model_key=body.model_key,
            )
            scaffold_answer = _salvage_unsectioned_answer(scaffold_answer, serialized_sources)
            scaffold_answer = _ensure_legal_sections(scaffold_answer)
            scaffold_answer = _coerce_answer_to_citation_contract(scaffold_answer, serialized_sources)
            scaffold_answer = _overlay_confidence_section(
                scaffold_answer,
                derived_confidence,
                answer_basis,
                soft_conflicts=bool(signal_conflicts),
            )
            scaffold_valid, scaffold_reasons = _validate_grounded_answer(
                scaffold_answer,
                serialized_sources,
                legal_branch,
            )
            if scaffold_valid:
                return (
                    conversation,
                    scaffold_answer,
                    serialized_sources,
                    _resolved_generation_provider_name(selected_provider_name, selected_provider),
                    _resolved_generation_model_key(selected_provider, body.model_key),
                    derived_confidence,
                    answer_basis,
                )
            repaired_reasons = scaffold_reasons
        if answer_basis == "supplementary" and not _has_authoritative_support(serialized_sources):
            answer = _build_supplementary_only_answer(body.message, legal_branch, serialized_sources)
        else:
            answer = _build_grounded_fallback_response(
                body.message,
                serialized_sources,
                legal_branch,
                repaired_reasons,
                conflicts=signal_conflicts or None,
            )

    return (
        conversation,
        answer,
        serialized_sources,
        _resolved_generation_provider_name(selected_provider_name, selected_provider),
        _resolved_generation_model_key(selected_provider, body.model_key),
        derived_confidence,
        answer_basis,
    )


def persist_chat_turn(
    db: Session,
    conversation: Conversation,
    user_message: str,
    answer: str,
    citations: list[dict],
    provider_used: str,
    model_key: str | None,
    retrieval_mode: str,
    answer_confidence: str | None = None,
    answer_basis: str | None = None,
) -> tuple[Message, Message]:
    """Persist the user message and assistant answer as one chat turn.

    Args:
        db: Request-scoped database session.
        conversation: Conversation row receiving the new turn.
        user_message: Raw user prompt text.
        answer: Final assistant answer text.
        citations: Serialized citations attached to the answer.
        provider_used: Provider name used for generation.
        model_key: Concrete model used for generation, if specified.
        retrieval_mode: Retrieval mode used for this turn.
        answer_confidence: Confidence bucket persisted on the assistant message.
        answer_basis: Dominant source basis persisted on the assistant message.

    Returns:
        tuple[Message, Message]: Persisted user and assistant message rows.
    """
    public_citations = _public_citation_payloads(citations)
    user_record = Message(
        conversation_id=conversation.id,
        role="user",
        content=user_message,
        provider=None,
        model_key=None,
        retrieval_mode=retrieval_mode,
        answer_confidence=None,
        answer_basis=None,
        citations_json=None,
    )
    answer_record = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=answer,
        provider=provider_used,
        model_key=model_key,
        retrieval_mode=retrieval_mode,
        answer_confidence=answer_confidence,
        answer_basis=answer_basis,
        citations_json=public_citations,
    )
    if conversation.title == "محادثة جديدة" and user_message:
        conversation.title = _conversation_title_from_message(user_message)
    db.add_all([user_record, answer_record])
    db.commit()
    db.refresh(user_record)
    db.refresh(answer_record)
    db.refresh(conversation)
    return user_record, answer_record


def encode_sse(event: str, data: dict) -> str:
    """Encode a server-sent event frame.

    Args:
        event: SSE event name such as ``delta`` or ``done``.
        data: JSON-serializable payload for the event.

    Returns:
        str: Text/event-stream frame ready to send to the client.
    """
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def chunk_answer_for_stream(answer: str, chunk_size: int = 60) -> Iterable[str]:
    """Split a long answer into smaller chunks for SSE streaming.

    Args:
        answer: Final assistant answer text.
        chunk_size: Maximum character count per streamed chunk.

    Yields:
        str: Consecutive chunks of the assistant answer.
    """
    for index in range(0, len(answer), chunk_size):
        yield answer[index : index + chunk_size]
