import asyncio

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas import ChatStreamRequest
from app.services.chat_service import (
    chunk_answer_for_stream,
    encode_sse,
    _public_citation_payloads,
    persist_chat_turn,
    prepare_answer,
)
from app.services.provider_client import ProviderManager, SupportedProviderError, describe_provider_error
from app.core.config import get_settings


router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/stream")
async def stream_chat(
    body: ChatStreamRequest,
    db: Session = Depends(get_db),
):
    """Stream a chat answer over SSE and persist the completed turn.

    Args:
        body: Validated chat request payload.
        db: Request-scoped database session.

    Returns:
        StreamingResponse: SSE response yielding ``delta``, ``done``, or
        ``error`` events.
    """
    provider_manager = ProviderManager(get_settings())

    async def event_stream():
        """Yield incremental answer chunks followed by final metadata.

        Yields:
            str: Encoded server-sent event frames.
        """
        try:
            (
                conversation,
                answer,
                citations,
                provider_used,
                model_key,
                answer_confidence,
                answer_basis,
            ) = await prepare_answer(
                db=db,
                body=body,
                provider_manager=provider_manager,
            )
            public_citations = _public_citation_payloads(citations)
            _, answer_record = persist_chat_turn(
                db=db,
                conversation=conversation,
                user_message=body.message,
                answer=answer,
                citations=citations,
                provider_used=provider_used,
                model_key=model_key,
                retrieval_mode=body.retrieval_mode,
                answer_confidence=answer_confidence,
                answer_basis=answer_basis,
            )
            for chunk in chunk_answer_for_stream(answer):
                yield encode_sse("delta", {"delta": chunk})
                await asyncio.sleep(0.01)
            yield encode_sse(
                "done",
                {
                    "conversation_id": conversation.id,
                    "message_id": answer_record.id,
                    "sources": public_citations,
                    "retrieval_summary": {
                        "documents_used": sum(1 for item in public_citations if item["kind"] == "document"),
                        "web_used": sum(1 for item in public_citations if item["kind"] == "web"),
                    },
                    "provider_used": provider_used,
                    "model_key_used": model_key,
                    "answer_confidence": answer_confidence,
                    "answer_basis": answer_basis,
                },
            )
        except SupportedProviderError as exc:  # pragma: no cover - streamed failure path
            yield encode_sse("error", {"detail": describe_provider_error(exc)})
        except Exception as exc:  # pragma: no cover - streamed failure path
            yield encode_sse("error", {"detail": str(exc)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")
