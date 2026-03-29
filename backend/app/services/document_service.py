from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from fastapi import HTTPException, UploadFile
from pypdf import PdfReader
import pypdfium2 as pdfium
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.models import Chunk, Document
from app.prompts import render_vision_instruction
from app.schemas import DocumentItem, DocumentUploadResponse
from app.services.provider_client import ProviderManager
from app.utils.legal_branches import classify_legal_branch


settings = get_settings()

LEGAL_HEADING_RE = re.compile(
    r"(?m)^(?=\s*(?:مادة|المادة|باب|الباب|فصل|الفصل|أولاً|ثانياً|ثالثاً|رابعاً|خامساً|الطعن رقم|حكمت المحكمة|الوقائع)\b)"
)
LAW_NUMBER_RE = re.compile(r"(?:القانون|قانون)\s+رقم\s+(\d+)\s+لسنة\s+(\d{4})")
ARTICLE_RE = re.compile(r"(?:مادة|المادة)\s*(?:رقم\s*)?(\d+)")
COURT_RE = re.compile(r"(محكمة النقض|المحكمة الدستورية العليا|مجلس الدولة)")
DECISION_RE = re.compile(r"(?:الطعن|القضية)\s+رقم\s+([0-9/]+)")
DATE_RE = re.compile(r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


@dataclass
class ExtractionResult:
    """Normalized extraction output before chunking and embedding.

    Attributes:
        text: Full merged extracted text.
        page_count: Number of processed pages.
        extraction_mode: ``native`` or ``vision`` depending on extraction path.
        page_texts: Per-page extracted text segments.
    """

    text: str
    page_count: int
    extraction_mode: str
    page_texts: list[str]


def _safe_filename(name: str) -> str:
    """Return a filesystem-safe filename fragment."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned or "document"


def _decode_text_bytes(payload: bytes) -> str:
    """Decode plain-text uploads using a small Arabic-friendly codec set."""
    for encoding in ("utf-8-sig", "utf-8", "cp1256", "windows-1256"):
        try:
            return payload.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    return payload.decode("utf-8", errors="ignore").strip()


def _extract_text_from_docx(payload: bytes) -> str:
    """Extract paragraph text from a DOCX payload."""
    doc = DocxDocument(io.BytesIO(payload))
    return "\n".join(paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()).strip()


def _pdf_page_to_png_bytes(payload: bytes, page_index: int) -> bytes:
    """Render one PDF page to PNG bytes for model-based vision extraction."""
    document = pdfium.PdfDocument(payload)
    page = document[page_index]
    image = page.render(scale=2).to_pil()
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _vision_instruction(filename: str, page_number: int | None = None) -> str:
    """Build the Arabic extraction instruction passed to vision models."""
    return render_vision_instruction(filename, page_number)


def extract_text_from_payload(
    payload: bytes,
    filename: str,
    content_type: str | None,
    provider_manager: ProviderManager,
    app_settings: Settings | None = None,
) -> ExtractionResult:
    """Extract text from uploaded files using native parsing or model vision.

    Args:
        payload: Raw uploaded file bytes.
        filename: Original uploaded filename.
        content_type: Uploaded MIME type when available.
        provider_manager: Provider resolver used for image-based extraction.
        app_settings: Optional settings override used mainly in tests.

    Returns:
        ExtractionResult: Normalized extracted text and page metadata.

    Raises:
        HTTPException: If the file type is unsupported.
    """
    config = app_settings or settings
    lower_name = filename.lower()
    suffix = Path(lower_name).suffix

    if suffix == ".txt" or (content_type or "").startswith("text/"):
        text = _decode_text_bytes(payload)
        return ExtractionResult(text=text, page_count=1, extraction_mode="native", page_texts=[text])

    if suffix == ".docx":
        text = _extract_text_from_docx(payload)
        return ExtractionResult(text=text, page_count=1, extraction_mode="native", page_texts=[text])

    if suffix in IMAGE_EXTENSIONS or (content_type or "").startswith("image/"):
        _, vision_provider = provider_manager.get_vision_provider()
        result = vision_provider.extract_text_from_images(
            [payload],
            instruction=_vision_instruction(filename),
            model_key=None,
        )
        return ExtractionResult(
            text=result.text.strip(),
            page_count=1,
            extraction_mode="vision",
            page_texts=[result.text.strip()],
        )

    if suffix == ".pdf" or content_type == "application/pdf":
        reader = PdfReader(io.BytesIO(payload))
        page_texts: list[str] = []
        extraction_mode = "native"
        _, vision_provider = provider_manager.get_vision_provider()
        max_pages = min(len(reader.pages), config.vision_max_pages)
        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if len(text) >= config.vision_native_text_threshold or index > max_pages:
                page_texts.append(text)
                continue
            image_bytes = _pdf_page_to_png_bytes(payload, index - 1)
            vision_result = vision_provider.extract_text_from_images(
                [image_bytes],
                instruction=_vision_instruction(filename, page_number=index),
                model_key=None,
            )
            page_texts.append(vision_result.text.strip())
            extraction_mode = "vision"
        merged = "\n\n".join(part for part in page_texts if part.strip()).strip()
        return ExtractionResult(
            text=merged,
            page_count=len(reader.pages),
            extraction_mode=extraction_mode,
            page_texts=page_texts,
        )

    raise HTTPException(status_code=400, detail="Unsupported file type")


def _sliding_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split fallback text into overlapping windows when structure is missing."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def _extract_metadata(text: str, title: str, page: int | None) -> dict:
    """Extract lightweight legal metadata from a chunk of text."""
    combined = f"{title}\n{text}"
    law_match = LAW_NUMBER_RE.search(combined)
    article_match = ARTICLE_RE.search(text)
    court_match = COURT_RE.search(combined)
    decision_match = DECISION_RE.search(combined)
    date_match = DATE_RE.search(combined)
    metadata = {
        "title": title,
        "page": page,
        "law_number": law_match.group(1) if law_match else None,
        "law_year": law_match.group(2) if law_match else None,
        "article_number": article_match.group(1) if article_match else None,
        "court": court_match.group(1) if court_match else None,
        "decision_number": decision_match.group(1) if decision_match else None,
        "decision_date": date_match.group(1) if date_match else None,
        "legal_branch": classify_legal_branch(title, text, court=court_match.group(1) if court_match else None),
        "source_kind": "upload",
    }
    return metadata


def build_chunks(text: str, title: str, page_texts: list[str], app_settings: Settings | None = None) -> list[dict]:
    """Build chunk payloads using legal headings before token-window fallback.

    Args:
        text: Full extracted text for the document.
        title: Human-readable document title.
        page_texts: Per-page extracted text segments when available.
        app_settings: Optional settings override used mainly in tests.

    Returns:
        list[dict]: Chunk payloads with text and extracted metadata.
    """
    config = app_settings or settings
    results: list[dict] = []
    if page_texts:
        for page_number, page_text in enumerate(page_texts, start=1):
            parts = [part.strip() for part in LEGAL_HEADING_RE.split(page_text) if part.strip()]
            if len(parts) <= 1:
                parts = _sliding_chunks(page_text, config.chunk_size, config.chunk_overlap)
            for part in parts:
                metadata = _extract_metadata(part, title, page=page_number)
                results.append({"text": part, "metadata": metadata})
    else:
        parts = [part.strip() for part in LEGAL_HEADING_RE.split(text) if part.strip()]
        if len(parts) <= 1:
            parts = _sliding_chunks(text, config.chunk_size, config.chunk_overlap)
        for part in parts:
            metadata = _extract_metadata(part, title, page=None)
            results.append({"text": part, "metadata": metadata})
    return results


def _ensure_upload_dir() -> Path:
    """Create the upload directory if needed and return it."""
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    return settings.upload_path


def list_documents(db: Session) -> list[DocumentItem]:
    """Return indexed documents as API-facing metadata objects.

    Args:
        db: Request-scoped database session.

    Returns:
        list[DocumentItem]: Serialized document metadata records.
    """
    stmt = select(Document).order_by(Document.created_at.desc())
    documents = db.scalars(stmt).all()
    return [
        DocumentItem(
            id=document.id,
            filename=document.filename,
            title=document.title,
            mime_type=document.mime_type,
            source_kind=document.source_kind,
            source_url=document.source_url,
            legal_branch=document.legal_branch,
            extraction_mode=document.extraction_mode,
            page_count=document.page_count,
            chunk_count=document.chunk_count,
            created_at=document.created_at,
        )
        for document in documents
    ]


def delete_document(db: Session, document_id: int) -> None:
    """Delete a document record and remove its stored source file.

    Args:
        db: Request-scoped database session.
        document_id: Target document primary key.

    Returns:
        None

    Raises:
        HTTPException: If the document does not exist.
    """
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    upload_path = settings.upload_path / document.filename
    db.delete(document)
    db.commit()
    if upload_path.exists():
        upload_path.unlink(missing_ok=True)


def ingest_uploads(
    db: Session,
    uploads: list[UploadFile],
    provider_manager: ProviderManager,
    app_settings: Settings | None = None,
) -> DocumentUploadResponse:
    """Ingest uploaded files into the document and chunk tables.

    Args:
        db: Request-scoped database session.
        uploads: Uploaded files received from FastAPI.
        provider_manager: Provider resolver used for embeddings and vision.
        app_settings: Optional settings override used mainly in tests.

    Returns:
        DocumentUploadResponse: Aggregate ingest summary for the request.
    """
    config = app_settings or settings
    _, embedding_provider = provider_manager.get_embedding_provider()
    created_documents: list[Document] = []
    total_pages = 0
    total_chunks = 0
    extraction_mode = "native"
    upload_dir = _ensure_upload_dir()

    for upload in uploads:
        payload = upload.file.read()
        if not payload:
            continue
        if len(payload) > config.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=400, detail=f"{upload.filename} exceeds the upload limit")

        extracted = extract_text_from_payload(
            payload=payload,
            filename=upload.filename,
            content_type=upload.content_type,
            provider_manager=provider_manager,
            app_settings=config,
        )
        extraction_mode = "vision" if extracted.extraction_mode == "vision" else extraction_mode
        safe_name = f"{hashlib.sha1(payload).hexdigest()[:12]}_{_safe_filename(upload.filename)}"
        (upload_dir / safe_name).write_bytes(payload)
        document_branch = classify_legal_branch(Path(upload.filename).stem, extracted.text)

        document = Document(
            filename=safe_name,
            title=Path(upload.filename).stem,
            mime_type=upload.content_type or "application/octet-stream",
            source_kind="upload",
            legal_branch=document_branch,
            extraction_mode=extracted.extraction_mode,
            page_count=extracted.page_count,
            chunk_count=0,
            metadata_json={
                "original_filename": upload.filename,
                "legal_branch": document_branch,
            },
        )
        db.add(document)
        db.flush()

        chunk_payloads = build_chunks(
            text=extracted.text,
            title=document.title,
            page_texts=extracted.page_texts,
            app_settings=config,
        )
        embeddings = embedding_provider.embed([item["text"] for item in chunk_payloads], model_key=None)
        for index, (chunk_payload, embedding) in enumerate(zip(chunk_payloads, embeddings, strict=False)):
            metadata = chunk_payload["metadata"]
            chunk_branch = document_branch if document_branch != "general" else (metadata.get("legal_branch") or "general")
            if metadata.get("legal_branch") != chunk_branch:
                metadata = {
                    **metadata,
                    "chunk_legal_branch": metadata.get("legal_branch"),
                    "legal_branch": chunk_branch,
                }
            chunk = Chunk(
                document_id=document.id,
                chunk_index=index,
                text=chunk_payload["text"],
                embedding=embedding,
                page=metadata.get("page"),
                legal_branch=chunk_branch,
                article_number=metadata.get("article_number"),
                law_number=metadata.get("law_number"),
                law_year=metadata.get("law_year"),
                court=metadata.get("court"),
                metadata_json=metadata,
            )
            db.add(chunk)

        document.chunk_count = len(chunk_payloads)
        created_documents.append(document)
        total_pages += extracted.page_count
        total_chunks += len(chunk_payloads)

    db.commit()
    return DocumentUploadResponse(
        document_ids=[document.id for document in created_documents],
        page_count=total_pages,
        chunk_count=total_chunks,
        extraction_mode=extraction_mode,
    )
