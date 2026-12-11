from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend import models  # noqa: F401 - register SQLAlchemy models before create_all
from backend.api.answers import router as answer_router
from backend.api.chunking import router as chunking_router
from backend.api.ingestion import router as ingestion_router
from backend.api.processing import router as processing_router
from backend.api.resources import router as resource_router
from backend.api.search import router as search_router
from backend.config import settings
from backend.database import Base, engine, get_db
from backend.services.answer_generation import check_ollama_status
from backend.services.vector_store import COLLECTION_NAME, qdrant_session


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Local-first educational resource management backend.",
    lifespan=lifespan,
)

cors_origins = settings.get_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=bool(cors_origins),
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(resource_router)
app.include_router(processing_router)
app.include_router(chunking_router)
app.include_router(ingestion_router)
app.include_router(search_router)
app.include_router(answer_router)


@app.get("/")
def root():
    return {
        "message": "Welcome to SAHA Resource Hub",
        "version": settings.APP_VERSION,
        "status": "running",
    }


@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "application": settings.APP_NAME,
                "database": "disconnected",
            },
        )

    return {
        "status": "healthy",
        "application": settings.APP_NAME,
        "database": "connected",
    }


@app.get("/ready")
def readiness_check(db: Session = Depends(get_db)):
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
        db_status = {"status": "connected"}
    except Exception:
        db_ok = False
        db_status = {"status": "disconnected"}

    qdrant_ok = False
    qdrant_collection_exists = False
    try:
        with qdrant_session() as client:
            qdrant_ok = True
            qdrant_collection_exists = client.collection_exists(COLLECTION_NAME)
            points_count = (
                client.get_collection(COLLECTION_NAME).points_count
                if qdrant_collection_exists
                else 0
            )
        qdrant_status = {
            "status": "ready" if qdrant_collection_exists else "uninitialized",
            "collection": COLLECTION_NAME,
            "collection_exists": qdrant_collection_exists,
            "points_count": points_count,
        }
    except Exception as exc:
        qdrant_status = {
            "status": "unavailable",
            "collection": COLLECTION_NAME,
            "collection_exists": False,
            "detail": str(exc),
        }

    ollama_status = check_ollama_status()
    ollama_server_ok = ollama_status.get("server_status") == "available"
    ollama_model_ok = bool(ollama_status.get("model_available"))
    ollama_ready = ollama_server_ok and ollama_model_ok

    core_ready = db_ok and qdrant_ok
    search_ready = core_ready and qdrant_collection_exists
    answer_ready = search_ready and ollama_ready

    if not core_ready:
        overall_status = "unavailable"
    elif ollama_ready:
        overall_status = "ready"
    else:
        overall_status = "degraded"

    payload = {
        "status": overall_status,
        "application": settings.APP_NAME,
        "dependencies": {
            "database": db_status,
            "qdrant": qdrant_status,
            "ollama": ollama_status,
        },
        "capabilities": {
            "ingestion": core_ready,
            "search": search_ready,
            "answer_generation": answer_ready,
        },
    }

    if not core_ready:
        return JSONResponse(status_code=503, content=payload)
    return payload
