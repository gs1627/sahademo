from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services.answer_generation import generate_grounded_answer
from backend.services.storage_utils import validate_resource_id

router = APIRouter(prefix="/api/v1/answer", tags=["Grounded Answers"])


class AnswerRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    resource_id: str | None = None


@router.post("/")
def answer_question(request: AnswerRequest):
    cleaned_query = request.query.strip()
    if len(cleaned_query) < 3:
        raise HTTPException(
            status_code=422,
            detail="Query must contain at least 3 non-whitespace characters.",
        )

    if request.resource_id is not None:
        try:
            validate_resource_id(request.resource_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        return generate_grounded_answer(
            query=cleaned_query,
            top_k=request.top_k,
            resource_id=request.resource_id,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Grounded answer generation failed.",
        ) from exc
