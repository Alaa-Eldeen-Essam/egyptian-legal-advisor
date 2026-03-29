from __future__ import annotations

import json
from typing import Iterable

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.models import Conversation, Message
from app.schemas import ChatStreamRequest
from app.services.provider_client import ProviderManager
from app.services.retrieval_service import SourceEvidence, retrieve_local_sources, retrieve_web_sources


settings = get_settings()


def _conversation_title_from_message(message: str) -> str:
    """Build a short conversation title from the user's first message.

    Args:
        message: Raw first user message.

    Returns:
        str: Trimmed conversation title suitable for the sidebar.
    """
    title = message.strip().splitlines()[0]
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


def _build_system_prompt(sources: list[dict]) -> str:
    """Assemble the Arabic legal-answer prompt with attached evidence.

    Args:
        sources: Serialized citations available to the assistant.

    Returns:
        str: System prompt instructing the model to answer with citations.
    """
    lines = [
        "أنت مساعد قانوني مصري متخصص.",
        "أجب بالعربية الفصحى فقط ما لم يطلب المستخدم غير ذلك.",
        "التزم حصراً بالمصادر المتاحة لك أدناه.",
        "كل ادعاء قانوني جوهري يجب أن يحمل استشهاداً مثل [1] أو [2].",
        "إذا كانت الأدلة غير كافية أو متعارضة، اذكر ذلك صراحة ولا تعطِ جواباً قاطعاً.",
        "الرد يجب أن يتكون من الأقسام التالية فقط: الخلاصة، الأساس القانوني، المصادر، تنبيه.",
        "يجب أن يوضح قسم التنبيه أن الرد معلوماتي وليس بديلاً عن استشارة محام مرخص.",
        "",
        "المصادر المتاحة:",
    ]
    for source in sources:
        meta_bits = [source["citation_marker"], source["citation_label"]]
        if source.get("page"):
            meta_bits.append(f"صفحة {source['page']}")
        if source.get("article_number"):
            meta_bits.append(f"مادة {source['article_number']}")
        if source.get("url"):
            meta_bits.append(source["url"])
        lines.append(" | ".join(str(bit) for bit in meta_bits if bit))
        lines.append(source["excerpt"])
        lines.append("")
    return "\n".join(lines).strip()


def _ensure_legal_sections(answer: str) -> str:
    """Force responses to follow the chat contract's required sections.

    Args:
        answer: Raw model output.

    Returns:
        str: Normalized answer containing the required legal sections.
    """
    sections = ["الخلاصة", "الأساس القانوني", "المصادر", "تنبيه"]
    normalized = answer.strip()
    if all(section in normalized for section in sections):
        if "ليس بديلاً عن استشارة" not in normalized and "لا يغني عن استشارة" not in normalized:
            normalized += "\n\nتنبيه\nهذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
        return normalized

    return (
        f"الخلاصة\n{normalized}\n\n"
        "الأساس القانوني\nتعذر على النموذج تنسيق الأساس القانوني بالكامل، لكن الإجابة أعلاه مبنية على المصادر المرفقة.\n\n"
        "المصادر\nراجع الاستشهادات المدرجة في الرد والمصادر المرفقة.\n\n"
        "تنبيه\nهذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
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
            document_ids=body.document_ids,
            app_settings=config,
        )

    web_sources: list[SourceEvidence] = []
    if body.retrieval_mode == "web":
        web_sources = await retrieve_web_sources(db, body.message, provider_manager, config)
    elif body.retrieval_mode == "hybrid":
        if len(local_sources) < 3:
            web_sources = await retrieve_web_sources(db, body.message, provider_manager, config)

    ordered_sources = local_sources + web_sources
    serialized_sources = [_serialize_source(source, index) for index, source in enumerate(ordered_sources, start=1)]
    if not serialized_sources:
        answer = (
            "الخلاصة\nلا أستطيع تقديم إجابة موثوقة لأنني لم أجد أساساً كافياً في المستندات المرفوعة "
            "أو في المواقع القانونية الرسمية المسموح بها.\n\n"
            "الأساس القانوني\nلا توجد مواد أو أحكام كافية لبناء جواب قانوني دقيق.\n\n"
            "المصادر\nلا توجد مصادر موثوقة كافية.\n\n"
            "تنبيه\nهذا الرد لأغراض معلوماتية عامة ولا يغني عن استشارة محام مرخص."
        )
        return conversation, answer, [], selected_provider_name, body.model_key

    history_stmt = (
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.asc())
        .limit(12)
    )
    history = db.scalars(history_stmt).all()
    system_prompt = _build_system_prompt(serialized_sources)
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
