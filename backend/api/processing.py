from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import get_db
from backend.models import Resource
from backend.services.pdf_processor import extract_pdf_text
from backend.services.storage_utils import (
    resolve_safe_path,
    resource_lock,
    validate_resource_id,
)

router = APIRouter(prefix="/api/v1/resources", tags=["PDF Processing"])


@router.post("/{resource_id}/process")
def process_resource(
    resource_id: str,
    db: Session = Depends(get_db)
):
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

    try:
        pdf_path = resolve_safe_path(
            settings.ORIGINALS_DIR, resource.stored_filename
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=500,
            detail="Invalid stored file reference."
        ) from exc

    output_path = settings.PROCESSED_DIR / f"{resource_id}.json"

    if not pdf_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Original PDF file not found."
        )

    with resource_lock(resource_id):
        try:
            result = extract_pdf_text(
                pdf_path=pdf_path,
                output_path=output_path,
                resource_id=resource_id
            )

            return {
                "message": "PDF processed successfully.",
                "resource": result
            }

        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="PDF processing failed."
            ) from exc
