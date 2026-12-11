from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import get_db
from backend.models import Resource
from backend.services.chunking import chunk_document
from backend.services.embedding import generate_embeddings, save_embeddings_file
from backend.services.indexing import index_resource_embeddings
from backend.services.pdf_processor import extract_pdf_text
from backend.services.storage_utils import (
    atomic_write_json,
    read_json_file,
    resolve_safe_path,
    resource_lock,
    validate_resource_id,
)

router = APIRouter(prefix="/api/v1/resources", tags=["Ingestion & Indexing"])


def _get_resource_or_404(db: Session, resource_id: str) -> Resource:
    try:
        validate_resource_id(resource_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    resource = db.query(Resource).filter(Resource.id == resource_id).first()
    if resource is None:
        raise HTTPException(status_code=404, detail="Resource not found.")
    return resource


@router.post("/{resource_id}/embed")
def embed_resource(resource_id: str, db: Session = Depends(get_db)):
    _get_resource_or_404(db, resource_id)

    chunks_path = settings.PROCESSED_DIR / f"{resource_id}_chunks.json"
    embeddings_path = settings.PROCESSED_DIR / f"{resource_id}_embeddings.json"

    with resource_lock(resource_id):
        if not chunks_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Chunk the document before generating embeddings.",
            )

        try:
            chunks_data = read_json_file(chunks_path)
            if chunks_data.get("resource_id") != resource_id:
                raise ValueError("Chunks resource_id does not match target resource.")

            embeddings_data = generate_embeddings(chunks_data)
            save_embeddings_file(embeddings_data, embeddings_path)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Embedding generation failed.",
            ) from exc

    return {
        "message": "Embeddings generated successfully.",
        "resource_id": resource_id,
        "embedding_model": embeddings_data["embedding_model"],
        "embedding_dimension": embeddings_data["embedding_dimension"],
        "total_embeddings": embeddings_data["total_embeddings"],
        "embedding_method": embeddings_data["embedding_method"],
        "output_file": str(embeddings_path),
    }


@router.post("/{resource_id}/index")
def index_resource(resource_id: str, db: Session = Depends(get_db)):
    _get_resource_or_404(db, resource_id)

    embeddings_path = settings.PROCESSED_DIR / f"{resource_id}_embeddings.json"

    with resource_lock(resource_id):
        if not embeddings_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Generate embeddings before indexing.",
            )

        try:
            embeddings_data = read_json_file(embeddings_path)
            report = index_resource_embeddings(
                resource_id=resource_id,
                embeddings_data=embeddings_data,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Vector indexing failed.",
            ) from exc

    return {
        "message": "Resource indexed successfully.",
        **report,
    }


@router.post("/{resource_id}/ingest")
def ingest_resource(resource_id: str, db: Session = Depends(get_db)):
    resource = _get_resource_or_404(db, resource_id)
    filename = resource.filename
    stored_filename = resource.stored_filename
    db.close()

    try:
        pdf_path = resolve_safe_path(
            settings.ORIGINALS_DIR, stored_filename
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail="Invalid stored file reference.") from exc

    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Original PDF file not found.")

    processed_path = settings.PROCESSED_DIR / f"{resource_id}.json"
    chunks_path = settings.PROCESSED_DIR / f"{resource_id}_chunks.json"
    embeddings_path = settings.PROCESSED_DIR / f"{resource_id}_embeddings.json"

    with resource_lock(resource_id):
        try:
            extraction_result = extract_pdf_text(
                pdf_path=pdf_path,
                output_path=processed_path,
                resource_id=resource_id,
            )

            document_data = read_json_file(processed_path)
            chunks_result = chunk_document(
                document_data,
                max_chars=1000,
                overlap=150,
            )

            if chunks_result["total_chunks"] == 0:
                raise ValueError(
                    "No extractable text found in PDF. Scanned/image-only PDFs are not supported without OCR."
                )

            atomic_write_json(chunks_path, chunks_result, indent=2)

            embeddings_result = generate_embeddings(chunks_result)
            save_embeddings_file(embeddings_result, embeddings_path)

            indexing_result = index_resource_embeddings(
                resource_id=resource_id,
                embeddings_data=embeddings_result,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Resource ingestion failed.",
            ) from exc

    return {
        "message": "Resource ingestion completed successfully.",
        "status": "completed",
        "resource_id": resource_id,
        "filename": filename,
        "searchable": True,
        "stages": {
            "extraction": extraction_result,
            "chunking": {
                "total_pages": chunks_result["total_pages"],
                "total_chunks": chunks_result["total_chunks"],
                "chunk_size": chunks_result["chunk_size"],
                "overlap": chunks_result["overlap"],
                "unresolved_glyph_marker": chunks_result["unresolved_glyph_marker"],
                "content_analysis_version": chunks_result["content_analysis_version"],
                "chunks_by_page": chunks_result["chunks_by_page"],
                "output_file": str(chunks_path),
            },
            "embedding": {
                "embedding_model": embeddings_result["embedding_model"],
                "embedding_dimension": embeddings_result["embedding_dimension"],
                "total_embeddings": embeddings_result["total_embeddings"],
                "embedding_method": embeddings_result["embedding_method"],
                "output_file": str(embeddings_path),
            },
            "indexing": indexing_result,
        },
    }
