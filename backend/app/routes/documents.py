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
    return {"documents": list_documents(db)}


@router.post("/upload", response_model=DocumentUploadResponse)
def upload_documents(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    provider_manager = ProviderManager(get_settings())
    return ingest_uploads(db=db, uploads=files, provider_manager=provider_manager)


@router.delete("/{document_id}")
def remove_document(document_id: int, db: Session = Depends(get_db)) -> dict:
    delete_document(db, document_id)
    return {"status": "deleted", "document_id": document_id}

