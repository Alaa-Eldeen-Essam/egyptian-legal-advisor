from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.models import Conversation
from app.schemas import ConversationDetail, ConversationSummary, ConversationUpdateRequest, MessageItem


router = APIRouter(prefix="/api/chat/conversations", tags=["conversations"])


def _to_summary(conversation: Conversation) -> ConversationSummary:
    """Convert a conversation ORM row into the sidebar summary payload.

    Args:
        conversation: Conversation ORM instance fetched from the database.

    Returns:
        ConversationSummary: Serialized sidebar summary object.
    """
    return ConversationSummary(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


@router.get("")
def list_conversations(db: Session = Depends(get_db)) -> dict:
    """Return all saved conversations ordered by most recent activity.

    Args:
        db: Request-scoped database session.

    Returns:
        dict: JSON object with a ``conversations`` list.
    """
    conversations = db.scalars(select(Conversation).order_by(Conversation.updated_at.desc())).all()
    return {"conversations": [_to_summary(item) for item in conversations]}


@router.get("/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: int, db: Session = Depends(get_db)) -> ConversationDetail:
    """Return one conversation together with its ordered message history.

    Args:
        conversation_id: Target conversation primary key.
        db: Request-scoped database session.

    Returns:
        ConversationDetail: Serialized conversation and message history.

    Raises:
        HTTPException: If the conversation does not exist.
    """
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return ConversationDetail(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=[
            MessageItem(
                id=message.id,
                role=message.role,
                content=message.content,
                provider=message.provider,
                model_key=message.model_key,
                retrieval_mode=message.retrieval_mode,
                answer_confidence=message.answer_confidence,
                answer_basis=message.answer_basis,
                citations_json=message.citations_json,
                sources=message.citations_json,
                created_at=message.created_at,
            )
            for message in conversation.messages
        ],
    )


@router.patch("/{conversation_id}")
def rename_conversation(
    conversation_id: int,
    body: ConversationUpdateRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Rename an existing conversation.

    Args:
        conversation_id: Target conversation primary key.
        body: Validated rename payload.
        db: Request-scoped database session.

    Returns:
        dict: JSON object containing the updated conversation summary.

    Raises:
        HTTPException: If the conversation does not exist.
    """
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    conversation.title = body.title.strip()
    db.commit()
    db.refresh(conversation)
    return {"conversation": _to_summary(conversation)}


@router.delete("/{conversation_id}")
def delete_conversation(conversation_id: int, db: Session = Depends(get_db)) -> dict:
    """Delete a conversation and all of its persisted messages.

    Args:
        conversation_id: Target conversation primary key.
        db: Request-scoped database session.

    Returns:
        dict: JSON object confirming deletion.

    Raises:
        HTTPException: If the conversation does not exist.
    """
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.delete(conversation)
    db.commit()
    return {"status": "deleted", "conversation_id": conversation_id}
