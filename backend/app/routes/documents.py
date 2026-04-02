from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.database import get_db
from app.schemas import DocumentUploadResponse, LegalBranchLiteral
from app.services.document_service import delete_document, ingest_uploads, list_documents
from app.services.provider_client import (
    ProviderManager,
    SupportedProviderError,
    describe_provider_error,
    is_quota_exhausted_error,
)


router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.get("")
def get_documents(db: Session = Depends(get_db)) -> dict:
    """Return all indexed documents visible to the single-tenant app.

    Args:
        db: Request-scoped database session.

    Returns:
        dict: JSON object with a ``documents`` list.
    """
    return {"documents": list_documents(db)}


@router.post("/upload", response_model=DocumentUploadResponse)
def upload_documents(
    files: list[UploadFile] = File(...),
    legal_branch: LegalBranchLiteral = Form("all"),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Upload files and push them through extraction, chunking, and indexing.

    Args:
        files: Uploaded legal files supplied as multipart form data.
        legal_branch: Optional manual branch override applied to all uploaded
            files in the request. Use ``all`` to keep automatic classification.
        db: Request-scoped database session.

    Returns:
        DocumentUploadResponse: Aggregate ingest summary for the uploaded files.
    """
    provider_manager = ProviderManager(get_settings())
    try:
        return ingest_uploads(
            db=db,
            uploads=files,
            provider_manager=provider_manager,
            legal_branch_override=legal_branch,
        )
    except SupportedProviderError as exc:
        status_code = 503 if is_quota_exhausted_error(exc) else 502
        raise HTTPException(status_code=status_code, detail=describe_provider_error(exc)) from exc


@router.delete("/{document_id}")
def remove_document(document_id: int, db: Session = Depends(get_db)) -> dict:
    """Delete one document and its chunk rows.

    Args:
        document_id: Target document primary key.
        db: Request-scoped database session.

    Returns:
        dict: JSON object confirming deletion.
    """
    delete_document(db, document_id)
    return {"status": "deleted", "document_id": document_id}
