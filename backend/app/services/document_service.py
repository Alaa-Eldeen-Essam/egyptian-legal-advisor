from __future__ import annotations

from collections import Counter
import hashlib
import io
import re
import unicodedata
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
from app.utils.legal_branches import (
    classify_legal_branch,
    normalize_branch_filter,
    normalize_legal_text,
)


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
DIGIT_TRANSLATION_TABLE = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
LAW_REFERENCE_PATTERNS = (
    re.compile(
        r"(?:القانون|قانون|القرار|قرار|المرسوم(?:\s+بقانون)?|مرسوم(?:\s+بقانون)?|اللائحة(?:\s+التنفيذية)?)\s+"
        r"(?:رقم\s*)?(\d{1,5})\s+(?:لسنة|لعام)\s*(\d{4})"
    ),
    re.compile(r"رقم\s+(\d{1,5})\s+(?:لسنة|لعام)\s*(\d{4})"),
)
ARTICLE_NUMBER_PATTERNS = (
    re.compile(r"(?:مادة|المادة)\s*(?:رقم\s*)?\(?\s*(\d{1,4})\s*\)?"),
    re.compile(r"(?:البند|الفقرة)\s*(?:رقم\s*)?\(?\s*(\d{1,4})\s*\)?"),
)
ARTICLE_ORDINAL_PATTERNS = (
    re.compile(r"(?:مادة|المادة)\s+(الأولى|الاولى|الأول|الاول|الثانية|الثالثة|الرابعة|الخامسة|السادسة|السابعة|الثامنة|التاسعة|العاشرة)"),
)
DECISION_NUMBER_PATTERNS = (
    re.compile(r"(?:الطعن|الدعوى|القضية|الطلب|الحكم)\s+رقم\s+([0-9/\-]+)"),
    re.compile(r"رقم\s+([0-9/\-]+)\s+(?:قضائية|لسنة)"),
)
DECISION_DATE_PATTERNS = (
    re.compile(r"(?:جلسة|بتاريخ|صدر\s+في|الصادر\s+في)\s+(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})"),
    DATE_RE,
)
ARTICLE_ORDINAL_MAP = {
    normalize_legal_text("الأولى"): "1",
    normalize_legal_text("الاولى"): "1",
    normalize_legal_text("الأول"): "1",
    normalize_legal_text("الاول"): "1",
    normalize_legal_text("الثانية"): "2",
    normalize_legal_text("الثالثة"): "3",
    normalize_legal_text("الرابعة"): "4",
    normalize_legal_text("الخامسة"): "5",
    normalize_legal_text("السادسة"): "6",
    normalize_legal_text("السابعة"): "7",
    normalize_legal_text("الثامنة"): "8",
    normalize_legal_text("التاسعة"): "9",
    normalize_legal_text("العاشرة"): "10",
}
CANONICAL_COURTS = (
    ("المحكمة الدستورية العليا", ("المحكمة الدستورية العليا", "الدستورية العليا")),
    ("محكمة النقض", ("محكمة النقض",)),
    ("المحكمة الإدارية العليا", ("المحكمة الإدارية العليا", "المحكمه الاداريه العليا")),
    ("محكمة القضاء الإداري", ("محكمة القضاء الإداري", "محكمه القضاء الاداري")),
    ("مجلس الدولة", ("مجلس الدولة",)),
    ("محكمة الأسرة", ("محكمة الأسرة", "محكمة الاسرة", "محكمه الاسره")),
    ("محكمة الجنايات", ("محكمة الجنايات", "محكمه الجنايات")),
    ("محكمة الجنح", ("محكمة الجنح", "محكمه الجنح")),
    ("محكمة الجنح المستأنفة", ("محكمة الجنح المستأنفة", "محكمه الجنح المستأنفه")),
    ("المحكمة الاقتصادية", ("المحكمة الاقتصادية", "المحكمه الاقتصاديه")),
    ("محكمة استئناف القاهرة", ("محكمة استئناف القاهرة", "محكمه استئناف القاهره")),
    ("المحكمة العمالية", ("المحكمة العمالية", "المحكمه العماليه")),
)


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
    cleaned = re.sub(r"[^\w.-]+", "_", Path(name).name.strip())  # \w keeps Arabic letters; no path parts
    cleaned = cleaned.lstrip(".")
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


_PRESENTATION_FORMS_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
_DIGIT_RUN_RE = re.compile(r"[0-9\u0660-\u0669]{2,}")


def repair_visual_arabic(text: str) -> str:
    """Repair Arabic PDF text stored in visual order (common in Official Gazette PDFs).

    Such PDFs extract as presentation-form glyphs with mirrored brackets and reversed multi-digit numbers,
    which breaks search and law/article detection. Text that is not mostly presentation forms is returned as-is.
    """
    arabic = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF" or "\uFB50" <= ch <= "\uFEFF")
    if not arabic or len(_PRESENTATION_FORMS_RE.findall(text)) / arabic < 0.3:
        return text
    text = unicodedata.normalize("NFKC", text).replace("\u06CC", "\u064A").replace("\u06A9", "\u0643")
    text = text.translate(str.maketrans("\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9", "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"))
    text = text.translate(str.maketrans("()", ")(")).replace("\u0640", "")  # mirrored brackets, kashida
    text = re.sub(r"[\uE000-\uF8FF]", "", text)  # private-use glyphs some PDF fonts emit
    text = re.sub(r"(?<=[\u0621-\u064A])[ \t]+(?=[\u0649\u0629](?![\u0621-\u064A]))", "", text)  # "الت ى" -> "التى"
    text = re.sub(r"[ \t]{2,}", " ", text)
    return _DIGIT_RUN_RE.sub(lambda match: match.group(0)[::-1], text)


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
            text = repair_visual_arabic((page.extract_text() or "").strip())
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


def _normalize_legal_search_text(text: str) -> str:
    """Normalize digits and whitespace before metadata extraction.

    Args:
        text: Raw title or legal text.

    Returns:
        str: Search-friendly text with ASCII digits and collapsed whitespace.
    """
    normalized = (text or "").translate(DIGIT_TRANSLATION_TABLE)
    normalized = normalized.replace("\u200f", " ").replace("\u200e", " ").replace("\xa0", " ")
    return re.sub(r"\s+", " ", normalized).strip()


def _extract_law_reference(text: str) -> tuple[str | None, str | None]:
    """Extract a law or decision number with its reference year.

    Args:
        text: Combined title and chunk text.

    Returns:
        tuple[str | None, str | None]: Detected law number and law year.
    """
    search_text = _normalize_legal_search_text(text)
    for pattern in LAW_REFERENCE_PATTERNS:
        match = pattern.search(search_text)
        if match:
            return match.group(1), match.group(2)
    return None, None


def _extract_article_number(text: str) -> str | None:
    """Extract a legal article number from numeric or ordinal headings.

    Args:
        text: Chunk text to inspect.

    Returns:
        str | None: Detected article number when present.
    """
    search_text = _normalize_legal_search_text(text)
    for pattern in ARTICLE_NUMBER_PATTERNS:
        match = pattern.search(search_text)
        if match:
            return match.group(1)
    for pattern in ARTICLE_ORDINAL_PATTERNS:
        match = pattern.search(search_text)
        if not match:
            continue
        normalized_ordinal = normalize_legal_text(match.group(1))
        if normalized_ordinal in ARTICLE_ORDINAL_MAP:
            return ARTICLE_ORDINAL_MAP[normalized_ordinal]
    return None


def _extract_court_name(text: str) -> str | None:
    """Extract a canonical court name from the title or chunk text.

    Args:
        text: Combined title and chunk text.

    Returns:
        str | None: Canonical court name when detected.
    """
    normalized = normalize_legal_text(text)
    for canonical_name, variations in CANONICAL_COURTS:
        if any(normalize_legal_text(variation) in normalized for variation in variations):
            return canonical_name
    return None


def _extract_decision_number(text: str) -> str | None:
    """Extract a decision, case, or appeal number from legal text.

    Args:
        text: Combined title and chunk text.

    Returns:
        str | None: Detected decision identifier.
    """
    search_text = _normalize_legal_search_text(text)
    for pattern in DECISION_NUMBER_PATTERNS:
        match = pattern.search(search_text)
        if match:
            return match.group(1)
    return None


def _extract_decision_date(text: str) -> str | None:
    """Extract a decision date from legal text.

    Args:
        text: Combined title and chunk text.

    Returns:
        str | None: First detected legal date reference.
    """
    search_text = _normalize_legal_search_text(text)
    for pattern in DECISION_DATE_PATTERNS:
        match = pattern.search(search_text)
        if match:
            return match.group(1)
    return None


def _resolve_document_branch(
    title: str,
    full_text: str,
    chunk_payloads: list[dict],
    legal_branch_override: str | None,
) -> tuple[str, str | None]:
    """Resolve the stored document branch from override, full text, and chunks.

    Args:
        title: Human-readable document title.
        full_text: Full extracted text for the document.
        chunk_payloads: Candidate chunk payloads with metadata.
        legal_branch_override: Manual branch override supplied by the upload UI.

    Returns:
        tuple[str, str | None]: Effective stored branch and the automatic branch
        detected before any override was applied.
    """
    normalized_override = normalize_branch_filter(legal_branch_override)
    if normalized_override != "all":
        auto_branch = classify_legal_branch(title, full_text)
        return normalized_override, auto_branch

    auto_branch = classify_legal_branch(title, full_text)
    chunk_branches = [
        item["metadata"].get("legal_branch")
        for item in chunk_payloads
        if item.get("metadata", {}).get("legal_branch") not in {None, "general"}
    ]
    if not chunk_branches:
        return auto_branch, auto_branch

    branch_counts = Counter(chunk_branches)
    best_branch, best_count = branch_counts.most_common(1)[0]
    if auto_branch == "general" or best_branch == auto_branch or best_count >= 2:
        return best_branch, auto_branch
    return auto_branch, auto_branch


def _extract_metadata(text: str, title: str, page: int | None) -> dict:
    """Extract legal metadata from a chunk using Arabic-aware heuristics.

    Args:
        text: Chunk text extracted from the source document.
        title: Human-readable document title.
        page: Page number for the chunk when available.

    Returns:
        dict: Chunk metadata used for retrieval, citations, and filtering.
    """
    combined = f"{title}\n{text}"
    law_number, law_year = _extract_law_reference(title)  # the document's own law beats laws it cross-references
    if not law_number:
        law_number, law_year = _extract_law_reference(combined)
    article_number = _extract_article_number(text)
    court_name = _extract_court_name(combined)
    decision_number = _extract_decision_number(combined)
    decision_date = _extract_decision_date(combined)
    metadata = {
        "title": title,
        "page": page,
        "law_number": law_number,
        "law_year": law_year,
        "article_number": article_number,
        "court": court_name,
        "decision_number": decision_number,
        "decision_date": decision_date,
        "legal_branch": classify_legal_branch(title, text, court=court_name),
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
        return _inherit_law_reference(results)
    else:
        parts = [part.strip() for part in LEGAL_HEADING_RE.split(text) if part.strip()]
        if len(parts) <= 1:
            parts = _sliding_chunks(text, config.chunk_size, config.chunk_overlap)
        for part in parts:
            metadata = _extract_metadata(part, title, page=None)
            results.append({"text": part, "metadata": metadata})
    return _inherit_law_reference(results)


def _inherit_law_reference(chunks: list[dict]) -> list[dict]:
    """Give article chunks the law number/year of the nearest law heading before them.

    Splitting on legal headings separates "القانون رقم ... لسنة ..." from its articles; without this the articles
    lose their law reference, which breaks citations and conflict detection between documents.
    """
    law_number = law_year = None
    for chunk in chunks:
        metadata = chunk["metadata"]
        if metadata.get("law_number"):
            law_number, law_year = metadata["law_number"], metadata.get("law_year")
        elif law_number:
            metadata["law_number"], metadata["law_year"] = law_number, metadata.get("law_year") or law_year
    return chunks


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
    legal_branch_override: str | None = None,
    app_settings: Settings | None = None,
) -> DocumentUploadResponse:
    """Ingest uploaded files into the document and chunk tables.

    Args:
        db: Request-scoped database session.
        uploads: Uploaded files received from FastAPI.
        provider_manager: Provider resolver used for embeddings and vision.
        legal_branch_override: Optional branch override applied to all files in
            the upload request.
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
    normalized_override = normalize_branch_filter(legal_branch_override)
    applied_override = normalized_override if normalized_override != "all" else None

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
        chunk_payloads = build_chunks(
            text=extracted.text,
            title=Path(upload.filename).stem,
            page_texts=extracted.page_texts,
            app_settings=config,
        )
        document_branch, auto_detected_branch = _resolve_document_branch(
            title=Path(upload.filename).stem,
            full_text=extracted.text,
            chunk_payloads=chunk_payloads,
            legal_branch_override=applied_override,
        )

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
                "auto_detected_legal_branch": auto_detected_branch,
                "manual_legal_branch_override": applied_override,
            },
        )
        db.add(document)
        db.flush()

        embeddings = embedding_provider.embed([item["text"] for item in chunk_payloads], model_key=None)
        for index, (chunk_payload, embedding) in enumerate(zip(chunk_payloads, embeddings, strict=False)):
            metadata = chunk_payload["metadata"]
            detected_chunk_branch = metadata.get("legal_branch") or "general"
            chunk_branch = applied_override or (
                document_branch if document_branch != "general" else detected_chunk_branch
            )
            if detected_chunk_branch != chunk_branch:
                metadata = {
                    **metadata,
                    "detected_legal_branch": detected_chunk_branch,
                    "legal_branch": chunk_branch,
                }
            if applied_override:
                metadata = {
                    **metadata,
                    "manual_legal_branch_override": applied_override,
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
        applied_legal_branch=applied_override,
    )
