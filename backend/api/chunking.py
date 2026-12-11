from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import get_db
from backend.models import Resource
from backend.services.chunking import chunk_document
from backend.services.storage_utils import (
    atomic_write_json,
    read_json_file,
    resource_lock,
    validate_resource_id,
)

router = APIRouter(
    prefix="/api/v1/resources",
    tags=["Document Chunking"]
)


def _get_resource_or_404(db: Session, resource_id: str) -> Resource:
    try:
        validate_resource_id(resource_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    resource = (
        db.query(Resource)
        .filter(Resource.id == resource_id)
        .first()
    )
    if resource is None:
        raise HTTPException(
            status_code=404,
            detail="Resource not found."
        )
    return resource


@router.post("/{resource_id}/chunk")
def create_resource_chunks(
    resource_id: str,
    db: Session = Depends(get_db)
):
    _get_resource_or_404(db, resource_id)

    source_path = settings.PROCESSED_DIR / f"{resource_id}.json"
    output_path = settings.PROCESSED_DIR / f"{resource_id}_chunks.json"

    with resource_lock(resource_id):
        if not source_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Process the PDF before creating chunks."
            )

        try:
            document_data = read_json_file(source_path)

            if document_data.get("resource_id") != resource_id:
                raise ValueError("Processed document ID does not match.")

            result = chunk_document(
                document_data,
                max_chars=1000,
                overlap=150
            )

            if result["total_chunks"] == 0:
                raise ValueError("No extractable text found in processed document.")

            atomic_write_json(output_path, result, indent=2)

            return {
                "message": "Document chunking completed successfully.",
                "resource_id": resource_id,
                "total_pages": result["total_pages"],
                "total_chunks": result["total_chunks"],
                "chunk_size": result["chunk_size"],
                "overlap": result["overlap"],
                "unresolved_glyph_marker": result["unresolved_glyph_marker"],
                "chunks_by_page": result["chunks_by_page"],
                "output_file": str(output_path)
            }

        except (ValueError, KeyError) as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Document chunking failed: {exc}"
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Document chunking failed."
            ) from exc


@router.get("/{resource_id}/chunks")
def get_resource_chunks(
    resource_id: str,
    db: Session = Depends(get_db)
):
    _get_resource_or_404(db, resource_id)

    output_path = settings.PROCESSED_DIR / f"{resource_id}_chunks.json"

    if not output_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Chunks have not been generated yet."
        )

    try:
        return read_json_file(output_path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to load chunks."
        ) from exc
