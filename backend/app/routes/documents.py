from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.database import get_db
from app.schemas import DocumentUploadResponse
from app.services.document_service import delete_document, ingest_uploads, list_documents
from app.services.provider_client import ProviderManager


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
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Upload files and push them through extraction, chunking, and indexing.

    Args:
        files: Uploaded legal files supplied as multipart form data.
        db: Request-scoped database session.

    Returns:
        DocumentUploadResponse: Aggregate ingest summary for the uploaded files.
    """
    provider_manager = ProviderManager(get_settings())
    return ingest_uploads(db=db, uploads=files, provider_manager=provider_manager)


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
