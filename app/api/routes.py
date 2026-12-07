from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, status

from app.models.schemas import AskRequest, AskResponse, HealthResponse, SourceItem
from app.services.answer_generator import AnswerGenerator


router = APIRouter()


def get_answer_generator(request: Request) -> AnswerGenerator:
    generator = getattr(request.app.state, "answer_generator", None)
    if generator is not None:
        return generator

    store_dir = getattr(request.app.state, "store_dir", "data/vector_store")
    try:
        generator = AnswerGenerator(store_dir=store_dir)
        request.app.state.answer_generator = generator
        request.app.state.init_error = ""
        return generator
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Knowledge base file could not be read: {exc}",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"LLM service configuration error: {exc}",
        ) from exc


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    store_dir = Path(getattr(request.app.state, "store_dir", "data/vector_store"))
    init_error = getattr(request.app.state, "init_error", "")
    has_store = (store_dir / "metadata.json").exists() and (store_dir / "embeddings.npy").exists()

    if init_error or not has_store:
        detail = init_error or f"Vector store missing at {store_dir}."
        return HealthResponse(status="degraded", detail=detail)
    return HealthResponse(status="ok", detail="PDF chatbot service ready.")


@router.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest, request: Request) -> AskResponse:
    generator = get_answer_generator(request)
    try:
        result = generator.answer_question(payload.question)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Required data file could not be read: {exc}",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM or embedding service error: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error while generating answer: {exc}",
        ) from exc

    sources = [SourceItem(**src) for src in result.get("sources", [])]
    return AskResponse(answer=str(result.get("answer", "")), sources=sources)
