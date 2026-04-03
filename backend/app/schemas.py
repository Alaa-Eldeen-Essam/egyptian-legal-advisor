from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


ProviderLiteral = Literal["auto", "mistral", "gemini"]
RetrievalModeLiteral = Literal["hybrid", "documents", "web"]
LegalBranchLiteral = Literal[
    "all",
    "general",
    "family",
    "criminal_felony",
    "criminal_misdemeanor",
    "civil",
    "commercial",
    "labor",
    "administrative",
    "constitutional",
]


class ChatStreamRequest(BaseModel):
    """Payload for a streamed chat request.

    Attributes:
        message: User prompt that should be answered by the legal assistant.
        conversation_id: Existing conversation id to append to. When omitted,
            the backend creates a new conversation.
        retrieval_mode: Evidence strategy to use before generation.
        provider: Generation provider to use, or ``auto`` to defer to config.
        model_key: Optional explicit model override for the chosen provider.
        legal_branch: Optional branch filter applied during retrieval.
    """

    model_config = ConfigDict(protected_namespaces=())

    message: str = Field(min_length=1, max_length=8000)
    conversation_id: int | None = None
    retrieval_mode: RetrievalModeLiteral = "hybrid"
    provider: ProviderLiteral = "auto"
    model_key: str | None = None
    legal_branch: LegalBranchLiteral = "all"


class ConversationUpdateRequest(BaseModel):
    """Payload used to rename an existing conversation.

    Attributes:
        title: New conversation title shown in the sidebar.
    """

    title: str = Field(min_length=1, max_length=255)


class SourceItem(BaseModel):
    """Structured citation metadata returned to the frontend.

    Attributes:
        kind: Source origin, either an uploaded document or a web page.
        title: Human-readable title for the cited source.
        citation_label: Short label shown beside the citation marker.
        excerpt: Evidence excerpt used to support the answer.
        page: Source page number when available.
        article_number: Referenced legal article number when detected.
        law_number: Referenced law number when detected.
        law_year: Referenced law year when detected.
        court: Court name when the source is case law.
        decision_number: Decision or appeal number when detected.
        decision_date: Decision date when detected.
        url: Canonical URL for web citations.
        document_id: Internal uploaded-document identifier when relevant.
        legal_branch: Classified legal branch for the cited source.
        source_category: Internal source category for web citations.
        source_category_label: Human-readable category label for the source.
        trust_tier: Lower numbers indicate stronger source trust.
        can_support_authoritative_claims: Whether the source can substantively
            support legal conclusions.
        support_level: Internal source-strength bucket used for answer logic.
        support_label: Human-readable Arabic source-strength label.
        display_name: Curated source display name when available.
        content_scope: Whether a web citation used the full page or a
            deterministic compaction of that page.
        content_truncated: Whether the web grounding body had to be compacted.
    """

    kind: Literal["document", "web"]
    title: str
    citation_label: str
    excerpt: str
    page: int | None = None
    article_number: str | None = None
    law_number: str | None = None
    law_year: str | None = None
    court: str | None = None
    decision_number: str | None = None
    decision_date: str | None = None
    url: str | None = None
    document_id: int | None = None
    legal_branch: str | None = None
    source_category: str | None = None
    source_category_label: str | None = None
    trust_tier: int | None = None
    can_support_authoritative_claims: bool | None = None
    support_level: str | None = None
    support_label: str | None = None
    display_name: str | None = None
    content_scope: Literal["full_page", "compacted_full_page"] | None = None
    content_truncated: bool | None = None


class ConversationSummary(BaseModel):
    """Compact conversation metadata for sidebar listings.

    Attributes:
        id: Primary key of the conversation.
        title: Display title shown in the conversation rail.
        created_at: Timestamp when the conversation was created.
        updated_at: Timestamp of the latest persisted change.
    """

    id: int
    title: str
    created_at: datetime
    updated_at: datetime


class MessageItem(BaseModel):
    """Serialized chat message returned in conversation history.

    Attributes:
        id: Primary key of the message row.
        role: Message role, typically ``user`` or ``assistant``.
        content: Plain-text message content.
        provider: Provider used for assistant generation, when applicable.
        model_key: Concrete model used for the message, when captured.
        retrieval_mode: Retrieval mode used for this turn.
        answer_confidence: Confidence bucket assigned to assistant answers.
        answer_basis: Dominant source basis assigned to assistant answers.
        citations_json: Raw citation payload persisted on the message row.
        sources: Frontend-friendly alias of the citation payload.
        created_at: Timestamp when the message was saved.
    """

    model_config = ConfigDict(protected_namespaces=())

    id: int
    role: str
    content: str
    provider: str | None = None
    model_key: str | None = None
    retrieval_mode: str | None = None
    answer_confidence: str | None = None
    answer_basis: str | None = None
    citations_json: list[dict] | None = None
    sources: list[dict] | None = None
    created_at: datetime


class ConversationDetail(BaseModel):
    """Full conversation payload including ordered messages.

    Attributes:
        id: Primary key of the conversation.
        title: Display title shown in the UI.
        created_at: Timestamp when the conversation was created.
        updated_at: Timestamp of the latest persisted change.
        messages: Ordered message history for the conversation.
    """

    id: int
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageItem]


class DocumentItem(BaseModel):
    """Serialized document metadata for the upload drawer.

    Attributes:
        id: Primary key of the document row.
        filename: Stored filename on disk.
        title: Human-readable document title.
        mime_type: Uploaded content type.
        source_kind: Source category, such as ``upload``.
        source_url: Canonical URL when the source came from the web.
        legal_branch: Classified legal branch for the uploaded document.
        extraction_mode: Whether text came from native parsing or model vision.
        page_count: Number of pages processed for the document.
        chunk_count: Number of indexed chunks produced from the document.
        created_at: Timestamp when the document was ingested.
    """

    id: int
    filename: str
    title: str
    mime_type: str
    source_kind: str
    source_url: str | None
    legal_branch: str
    extraction_mode: str
    page_count: int
    chunk_count: int
    created_at: datetime


class DocumentUploadResponse(BaseModel):
    """Summary returned after ingesting one or more uploads.

    Attributes:
        document_ids: Database ids created during the ingest request.
        page_count: Total number of processed pages across all uploads.
        chunk_count: Total number of stored chunks across all uploads.
        extraction_mode: Highest extraction mode used in the ingest request.
        applied_legal_branch: Manual branch override applied at upload time, if
            one was supplied for the request.
    """

    document_ids: list[int]
    page_count: int
    chunk_count: int
    extraction_mode: str
    applied_legal_branch: str | None = None
