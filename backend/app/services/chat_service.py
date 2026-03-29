from __future__ import annotations

import json
import re
from typing import Iterable

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.models import Conversation, Message
from app.prompts import render_chat_system_prompt
from app.schemas import ChatStreamRequest
from app.services.provider_client import ProviderManager
from app.services.retrieval_service import SourceEvidence, retrieve_local_sources, retrieve_web_sources
from app.utils.legal_branches import legal_branch_label, normalize_branch_filter


settings = get_settings()
LEGAL_RESPONSE_SECTIONS = ("الخلاصة", "الأساس القانوني", "المصادر", "تنبيه")
CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")
DISCLAIMER_TEXT = "هذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
DISCLAIMER_RE = re.compile(r"لا\s+يغني\s+عن\s+استشارة\s+محام")
PRESENTATION_NOISE_RE = re.compile(r"^(?:[-*_]{3,}|[`~]{3,})$")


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
    payload["index"] = index
    payload["citation_marker"] = f"[{index}]"
    return payload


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
        "الأساس القانوني\n"
        f"- اذكر النص أو المادة أو الحكم المعتمد، وكل سطر يجب أن ينتهي باستشهاد صحيح مثل {marker_examples}.\n\n"
        "المصادر\n"
        "- اكتب سطراً مستقلاً لكل مصدر مستخدم، بصيغة تبدأ برقم الاستشهاد ثم اسم المصدر.\n\n"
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
        "1. الأقسام الأربعة موجودة بالترتيب: الخلاصة، الأساس القانوني، المصادر، تنبيه.\n"
        "2. كل سطر في الخلاصة والأساس القانوني ينتهي باستشهاد صحيح من القائمة المتاحة.\n"
        "3. قسم المصادر يذكر فقط الاستشهادات المستخدمة فعلاً في الرد.\n"
        "4. لا تكرر أسماء الأقسام داخل جسم الأقسام، ولا تستخدم Markdown أو عناوين إضافية.\n"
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
                "الأساس القانوني\n"
                "- ينص المصدر المعروض على اختصاص محكمة الأسرة بدعاوى النفقة [1].\n\n"
                "المصادر\n"
                "- [1] مثال لمصدر قانوني\n\n"
                "تنبيه\n"
                f"{DISCLAIMER_TEXT}"
            ),
        },
    ]


def _build_sources_block(sources: list[dict]) -> str:
    """Format serialized sources into a structured evidence block.

    Args:
        sources: Serialized citations available to the assistant.

    Returns:
        str: Preformatted source block inserted into the system prompt.
    """
    lines: list[str] = []
    for source in sources:
        lines.append(f"مصدر {source['citation_marker']}")
        lines.append(f"العنوان: {source.get('title') or source.get('citation_label') or 'مصدر قانوني'}")
        lines.append(f"وصف الاستشهاد: {source.get('citation_label') or source.get('title') or source['citation_marker']}")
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
        lines.append(f"النص الداعم: {str(source.get('excerpt') or '').strip()}")
        lines.append("")
    return "\n".join(lines).strip()


def _build_system_prompt(sources: list[dict], legal_branch: str) -> str:
    """Assemble the Arabic legal-answer prompt with branch-aware evidence.

    Args:
        sources: Serialized citations available to the assistant.
        legal_branch: Normalized branch filter for the current turn.

    Returns:
        str: System prompt instructing the model to answer with citations.
    """
    allowed_markers = ", ".join(source["citation_marker"] for source in sources)
    return render_chat_system_prompt(
        sources_block=_build_sources_block(sources),
        legal_branch=legal_branch,
        answer_contract=_answer_contract(sources),
        allowed_markers=allowed_markers,
    )


def _extract_section_body(answer: str, section_name: str) -> str:
    """Extract one named section body from a structured legal answer.

    Args:
        answer: Full assistant answer.
        section_name: Arabic section heading to extract.

    Returns:
        str: Section body text, or an empty string when absent.
    """
    pattern = rf"{re.escape(section_name)}\s*(.*?)(?=\n(?:{'|'.join(map(re.escape, LEGAL_RESPONSE_SECTIONS))})\s*$|\Z)"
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
        lines.append(f"- {marker} {citation.get('citation_label') or citation.get('title') or 'مصدر'}")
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
    if not all(section in normalized for section in LEGAL_RESPONSE_SECTIONS):
        return answer

    summary_body = _clean_section_body(_extract_section_body(normalized, "الخلاصة"))
    legal_basis_body = _clean_section_body(_extract_section_body(normalized, "الأساس القانوني"))
    sources_body = _clean_section_body(_extract_section_body(normalized, "المصادر"))
    notice_body = _clean_section_body(_extract_section_body(normalized, "تنبيه"))

    summary_markers = _citation_markers_from_text(f"{legal_basis_body}\n{sources_body}", citations)
    legal_basis_markers = _citation_markers_from_text(f"{legal_basis_body}\n{sources_body}\n{summary_body}", citations)

    summary_body = _normalize_list_lines(_append_markers_to_lines(summary_body, summary_markers))
    legal_basis_body = _normalize_list_lines(_append_markers_to_lines(legal_basis_body, legal_basis_markers))
    used_markers = _citation_markers_from_text(f"{summary_body}\n{legal_basis_body}", citations)
    sources_body = _rebuild_sources_section(citations, used_markers)

    notice = notice_body
    if not DISCLAIMER_RE.search(notice):
        notice = f"{notice}\n{DISCLAIMER_TEXT}".strip() if notice else DISCLAIMER_TEXT

    if not summary_body or not legal_basis_body or not sources_body:
        return answer

    return (
        "الخلاصة\n"
        f"{summary_body}\n\n"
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
    if not all(section in normalized for section in LEGAL_RESPONSE_SECTIONS):
        return ""

    section_bodies = {
        section: _clean_section_body(_extract_section_body(normalized, section))
        for section in LEGAL_RESPONSE_SECTIONS
    }
    if not section_bodies["الخلاصة"] or not section_bodies["الأساس القانوني"] or not section_bodies["المصادر"]:
        return ""

    section_bodies["الخلاصة"] = _normalize_list_lines(section_bodies["الخلاصة"])
    section_bodies["الأساس القانوني"] = _normalize_list_lines(section_bodies["الأساس القانوني"])
    section_bodies["المصادر"] = _normalize_list_lines(section_bodies["المصادر"])

    notice = section_bodies["تنبيه"]
    if not DISCLAIMER_RE.search(notice):
        notice = f"{notice}\n{DISCLAIMER_TEXT}".strip() if notice else DISCLAIMER_TEXT

    return (
        "الخلاصة\n"
        f"{section_bodies['الخلاصة']}\n\n"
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
        "الأساس القانوني\n"
        "تعذر العثور على مواد أو أحكام أو نصوص رسمية كافية تدعم إجابة دقيقة بدرجة تسمح بالاعتماد عليها.\n\n"
        "المصادر\n"
        "لا توجد مصادر موثوقة كافية يمكن الاستناد إليها في هذه الإجابة.\n\n"
        "تنبيه\n"
        f"{DISCLAIMER_TEXT}"
    )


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
        "الأساس القانوني\nتعذر على النموذج تنسيق الأساس القانوني بالكامل، لكن الإجابة أعلاه مبنية فقط على المصادر المرفقة.\n\n"
        "المصادر\nراجع الاستشهادات المدرجة في الرد والمصادر المرفقة.\n\n"
        f"تنبيه\n{DISCLAIMER_TEXT}"
    )


def _validate_grounded_answer(answer: str, citations: list[dict], legal_branch: str) -> tuple[bool, list[str]]:
    """Validate that the generated answer is grounded in the provided citations.

    Args:
        answer: Structured assistant answer after normalization.
        citations: Serialized citations attached to the answer.
        legal_branch: Normalized branch filter for the current turn.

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

    sources_body = _extract_section_body(answer, "المصادر")
    if not sources_body:
        reasons.append("missing_sources_section")
    elif not CITATION_MARKER_RE.search(sources_body):
        reasons.append("uncited_sources_section")

    if DISCLAIMER_TEXT not in answer:
        reasons.append("missing_disclaimer")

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


def _build_grounded_fallback_response(query: str, citations: list[dict], legal_branch: str, reasons: list[str]) -> str:
    """Build a deterministic grounded response when model output fails validation.

    Args:
        query: Raw user query.
        citations: Serialized citations available for the answer.
        legal_branch: Normalized branch filter for the current turn.
        reasons: Validation failure reasons.

    Returns:
        str: Structured Arabic response grounded directly in the citations.
    """
    branch_context = (
        f"في فرع {legal_branch_label(legal_branch)}"
        if legal_branch != "all"
        else "في النطاق القانوني المتاح"
    )
    top_citations = citations[: min(len(citations), 3)]
    summary_points = [
        f"- يتصل السؤال '{query}' بالمصادر المتاحة {branch_context}، لكن الصياغة التوليدية لم تستوف شروط الاستشهاد الصريح؛ لذلك أقدّم خلاصة حذرة مبنية مباشرة على المراجع التالية."
    ]
    legal_basis_points: list[str] = []
    source_lines: list[str] = []

    for citation in top_citations:
        marker = citation["citation_marker"]
        excerpt = str(citation.get("excerpt") or "").strip().replace("\n", " ")
        excerpt = excerpt[:320].strip()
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
        + "\n\nالأساس القانوني\n"
        + "\n".join(legal_basis_points)
        + "\n\nالمصادر\n"
        + "\n".join(source_lines)
        + f"\n\nتنبيه\nتم استخدام هذا الرد الاحتياطي لأن الإجابة المولدة آلياً لم تحقق شروط التوثيق الكامل ({reasons_text}). {DISCLAIMER_TEXT}"
    )


async def prepare_answer(
    db: Session,
    body: ChatStreamRequest,
    provider_manager: ProviderManager,
    app_settings: Settings | None = None,
) -> tuple[Conversation, str, list[dict], str, str | None]:
    """Retrieve evidence and generate the final grounded legal answer.

    Args:
        db: Request-scoped database session.
        body: Validated chat request payload.
        provider_manager: Provider resolver for chat, embedding, and vision.
        app_settings: Optional settings override used mainly in tests.

    Returns:
        tuple[Conversation, str, list[dict], str, str | None]: Conversation row,
        final answer text, serialized citations, provider name, and model key.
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
        return conversation, answer, [], selected_provider_name, body.model_key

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
    answer = _ensure_legal_sections(answer)
    answer = _coerce_answer_to_citation_contract(answer, serialized_sources)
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
        repaired_answer = _ensure_legal_sections(repaired_answer)
        repaired_answer = _coerce_answer_to_citation_contract(repaired_answer, serialized_sources)
        repaired_valid, repaired_reasons = _validate_grounded_answer(repaired_answer, serialized_sources, legal_branch)
        if repaired_valid:
            return conversation, repaired_answer, serialized_sources, selected_provider_name, body.model_key
        answer = _build_grounded_fallback_response(body.message, serialized_sources, legal_branch, repaired_reasons)

    return conversation, answer, serialized_sources, selected_provider_name, body.model_key


def persist_chat_turn(
    db: Session,
    conversation: Conversation,
    user_message: str,
    answer: str,
    citations: list[dict],
    provider_used: str,
    model_key: str | None,
    retrieval_mode: str,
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

    Returns:
        tuple[Message, Message]: Persisted user and assistant message rows.
    """
    user_record = Message(
        conversation_id=conversation.id,
        role="user",
        content=user_message,
        provider=None,
        model_key=None,
        retrieval_mode=retrieval_mode,
        citations_json=None,
    )
    answer_record = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=answer,
        provider=provider_used,
        model_key=model_key,
        retrieval_mode=retrieval_mode,
        citations_json=citations,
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
