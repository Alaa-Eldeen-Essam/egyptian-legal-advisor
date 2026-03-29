from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


ProviderLiteral = Literal["auto", "mistral", "gemini"]
RetrievalModeLiteral = Literal["hybrid", "documents", "web"]


class ChatStreamRequest(BaseModel):
    """Incoming payload for a streamed chat request."""

    model_config = ConfigDict(protected_namespaces=())

    message: str = Field(min_length=1, max_length=8000)
    conversation_id: int | None = None
    retrieval_mode: RetrievalModeLiteral = "hybrid"
    provider: ProviderLiteral = "auto"
    model_key: str | None = None
    document_ids: list[int] | None = None


class ConversationUpdateRequest(BaseModel):
    """Payload used to rename an existing conversation."""

    title: str = Field(min_length=1, max_length=255)


class SourceItem(BaseModel):
    """Structured citation data returned to the frontend."""

    kind: Literal["document", "web"]
    title: str
    citation_label: str
    excerpt: str
    page: int | None = None
    article_number: str | None = None
    law_number: str | None = None
    law_year: str | None = None
    court: str | None = None
    url: str | None = None
    document_id: int | None = None


class ConversationSummary(BaseModel):
    """Compact conversation metadata for the sidebar list."""

    id: int
    title: str
    created_at: datetime
    updated_at: datetime


class MessageItem(BaseModel):
    """Serialized chat message returned in conversation history."""

    model_config = ConfigDict(protected_namespaces=())

    id: int
    role: str
    content: str
    provider: str | None = None
    model_key: str | None = None
    retrieval_mode: str | None = None
    citations_json: list[dict] | None = None
    sources: list[dict] | None = None
    created_at: datetime


class ConversationDetail(BaseModel):
    """Full conversation payload including ordered messages."""

    id: int
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageItem]


class DocumentItem(BaseModel):
    """Serialized document metadata for the upload drawer."""

    id: int
    filename: str
    title: str
    mime_type: str
    source_kind: str
    source_url: str | None
    extraction_mode: str
    page_count: int
    chunk_count: int
    created_at: datetime


class DocumentUploadResponse(BaseModel):
    """Summary returned after ingesting one or more uploads."""

    document_ids: list[int]
    page_count: int
    chunk_count: int
    extraction_mode: str
