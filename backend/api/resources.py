import hashlib
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import get_db
from backend.models import Resource
from backend.services.storage_utils import resolve_safe_path, validate_resource_id

router = APIRouter(prefix="/api/v1/resources", tags=["Resources"])

MAX_FILE_SIZE = 25 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024


def _validate_resource_id_or_400(resource_id: str) -> str:
    try:
        return validate_resource_id(resource_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/", status_code=201)
def upload_resource(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    raw_name = (file.filename or "").replace("\x00", "")
    original_name = Path(raw_name).name.strip()

    if (
        not original_name
        or original_name.lower() == ".pdf"
        or not original_name.lower().endswith(".pdf")
    ):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    resource_id = str(uuid4())
    stored_filename = f"{resource_id}.pdf"
    destination = settings.ORIGINALS_DIR / stored_filename
    temporary = settings.ORIGINALS_DIR / f"{resource_id}.part"

    digest = hashlib.sha256()
    total_size = 0
    header = b""
    committed = False

    try:
        with temporary.open("wb") as output:
            while True:
                chunk = file.file.read(CHUNK_SIZE)

                if not chunk:
                    break

                if len(header) < 1024:
                    header += chunk[: 1024 - len(header)]

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="PDF exceeds the 25 MB upload limit."
                    )

                digest.update(chunk)
                output.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF file is empty."
            )

        if b"%PDF-" not in header:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file does not contain a valid PDF header."
            )

        temporary.replace(destination)

        resource = Resource(
            id=resource_id,
            filename=original_name,
            stored_filename=stored_filename,
            content_type="application/pdf",
            size_bytes=total_size,
            sha256=digest.hexdigest()
        )

        db.add(resource)
        db.commit()
        committed = True
        db.refresh(resource)

        return {
            "message": "Resource uploaded successfully.",
            "resource": {
                "id": resource.id,
                "filename": resource.filename,
                "size_bytes": resource.size_bytes,
                "sha256": resource.sha256,
                "created_at": resource.created_at.isoformat()
            }
        }

    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Resource upload failed."
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)
        if not committed:
            destination.unlink(missing_ok=True)
        file.file.close()


@router.get("/")
def list_resources(
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    if skip < 0 or limit < 1 or limit > 100:
        raise HTTPException(status_code=400, detail="Invalid pagination values.")

    resources = (
        db.query(Resource)
        .order_by(Resource.created_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )

    return {
        "total": db.query(Resource).count(),
        "resources": [
            {
                "id": item.id,
                "filename": item.filename,
                "size_bytes": item.size_bytes,
                "sha256": item.sha256,
                "created_at": item.created_at.isoformat()
            }
            for item in resources
        ]
    }


@router.get("/{resource_id}")
def get_resource(resource_id: str, db: Session = Depends(get_db)):
    _validate_resource_id_or_400(resource_id)
    resource = db.query(Resource).filter(Resource.id == resource_id).first()

    if resource is None:
        raise HTTPException(status_code=404, detail="Resource not found.")

    return {
        "id": resource.id,
        "filename": resource.filename,
        "size_bytes": resource.size_bytes,
        "sha256": resource.sha256,
        "created_at": resource.created_at.isoformat()
    }


@router.get("/{resource_id}/download")
def download_resource(resource_id: str, db: Session = Depends(get_db)):
    _validate_resource_id_or_400(resource_id)
    resource = db.query(Resource).filter(Resource.id == resource_id).first()

    if resource is None:
        raise HTTPException(status_code=404, detail="Resource not found.")

    try:
        file_path = resolve_safe_path(settings.ORIGINALS_DIR, resource.stored_filename)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail="Invalid stored file reference.") from exc

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Stored PDF file not found.")

    return FileResponse(
        path=file_path,
        media_type="application/pdf",
        filename=resource.filename
    )
