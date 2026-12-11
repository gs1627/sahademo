from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services.semantic_search import semantic_search
from backend.services.storage_utils import validate_resource_id

router = APIRouter(
    prefix="/api/v1/search",
    tags=["Semantic Search"]
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    resource_id: str | None = None


@router.post("/")
def search_resources(request: SearchRequest):
    cleaned_query = request.query.strip()
    if len(cleaned_query) < 3:
        raise HTTPException(
            status_code=422,
            detail="Query must contain at least 3 non-whitespace characters."
        )

    if request.resource_id is not None:
        try:
            validate_resource_id(request.resource_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        results = semantic_search(
            query=cleaned_query,
            top_k=request.top_k,
            resource_id=request.resource_id
        )

        return {
            "query": request.query,
            "total_results": len(results),
            "results": results
        }

    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Semantic search failed."
        ) from error
