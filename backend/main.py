from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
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
