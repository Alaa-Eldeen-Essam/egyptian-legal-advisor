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


def _build_sources_block(sources: list[dict]) -> str:
    """Format serialized sources into the prompt evidence block.

    Args:
        sources: Serialized citations available to the assistant.

    Returns:
        str: Preformatted source block inserted into the system prompt.
    """
    lines: list[str] = []
    for source in sources:
        meta_bits = [source["citation_marker"], source["citation_label"]]
        if source.get("legal_branch"):
            meta_bits.append(f"الفرع: {legal_branch_label(source['legal_branch'])}")
        if source.get("page"):
            meta_bits.append(f"صفحة {source['page']}")
        if source.get("article_number"):
            meta_bits.append(f"مادة {source['article_number']}")
        if source.get("court"):
            meta_bits.append(str(source["court"]))
        if source.get("url"):
            meta_bits.append(source["url"])
        lines.append(" | ".join(str(bit) for bit in meta_bits if bit))
        lines.append(str(source.get("excerpt") or "").strip())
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
    return render_chat_system_prompt(_build_sources_block(sources), legal_branch)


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


def _normalize_heading_variants(answer: str) -> str:
    """Normalize markdown-styled section headings into the canonical format.

    Args:
        answer: Raw or partially structured assistant answer.

    Returns:
        str: Answer text with plain heading lines for required sections.
    """
    normalized = answer.strip()
    for section in LEGAL_RESPONSE_SECTIONS:
        pattern = re.compile(
            rf"(?im)^\s*(?:\*+\s*)?{re.escape(section)}(?:\s*\*+)?\s*(?:[:：\-]+\s*)?"
        )
        normalized = pattern.sub(f"{section}\n", normalized)
    return normalized.strip()


def _ensure_legal_sections(answer: str) -> str:
    """Force responses to follow the chat contract's required sections.

    Args:
        answer: Raw model output.

    Returns:
        str: Normalized answer containing the required legal sections.
    """
    normalized = _normalize_heading_variants(answer)
    if all(section in normalized for section in LEGAL_RESPONSE_SECTIONS):
        if not DISCLAIMER_RE.search(normalized):
            normalized += f"\n\nتنبيه\n{DISCLAIMER_TEXT}"
        return normalized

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

    if "المصادر" not in answer:
        reasons.append("missing_sources_section")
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
    for item in history:
        messages.append({"role": item.role, "content": item.content})
    messages.append({"role": "user", "content": body.message})

    answer = selected_provider.generate(
        messages=messages,
        model_key=body.model_key,
        temperature=0.1,
    )
    answer = _ensure_legal_sections(answer)
    is_valid, reasons = _validate_grounded_answer(answer, serialized_sources, legal_branch)
    if not is_valid:
        answer = _build_grounded_fallback_response(body.message, serialized_sources, legal_branch, reasons)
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
