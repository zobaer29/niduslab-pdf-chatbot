import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import FileResponse

from app.models.schemas import AskRequest, AskResponse, HealthResponse, SourceItem
from app.services.answer_generator import AnswerGenerator


router = APIRouter()
STATIC_INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"
EXTRACTED_DIR = Path("data/extracted")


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


@router.get("/", include_in_schema=False)
def serve_web_ui() -> FileResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Web UI not found.")
    return FileResponse(STATIC_INDEX)


@router.get("/api/source-preview", include_in_schema=False)
def get_source_preview(
    type: str = Query(..., pattern="^(table|figure)$"),
    label: str = Query(..., min_length=1),
) -> dict[str, Any]:
    target = label.strip().lower()
    if type == "table":
        tables_file = EXTRACTED_DIR / "extracted_tables.json"
        if not tables_file.exists():
            raise HTTPException(status_code=404, detail="Extracted tables file not found.")
        tables = json.loads(tables_file.read_text(encoding="utf-8"))
        for tbl in tables:
            if str(tbl.get("table_number", "")).strip().lower() == target:
                return {
                    "type": "table",
                    "label": tbl.get("table_number", ""),
                    "caption": tbl.get("caption", ""),
                    "section": tbl.get("section", ""),
                    "page": tbl.get("page"),
                    "headers": tbl.get("headers", []),
                    "rows": tbl.get("rows", []),
                }
        raise HTTPException(status_code=404, detail=f"Table '{label}' not found.")

    figures_file = EXTRACTED_DIR / "extracted_figures.json"
    if not figures_file.exists():
        raise HTTPException(status_code=404, detail="Extracted figures file not found.")
    figures = json.loads(figures_file.read_text(encoding="utf-8"))
    for fig in figures:
        if str(fig.get("figure_number", "")).strip().lower() == target:
            img_name = Path(str(fig.get("image_path", ""))).name
            return {
                "type": "figure",
                "label": fig.get("figure_number", ""),
                "caption": fig.get("caption", ""),
                "section": fig.get("section", ""),
                "page": fig.get("page"),
                "image_url": f"/figures/{img_name}" if img_name else "",
            }
    raise HTTPException(status_code=404, detail=f"Figure '{label}' not found.")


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
