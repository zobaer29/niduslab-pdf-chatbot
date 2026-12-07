from typing import Literal

from pydantic import BaseModel, Field, field_validator


SourceType = Literal["text", "table", "figure", "formula"]


class AskRequest(BaseModel):
    question: str = Field(..., description="User question about Machine Learning Essentials.")

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        return cleaned


class SourceItem(BaseModel):
    section: str
    page: int = Field(..., ge=1, le=48)
    type: SourceType
    label: str = ""


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    detail: str = ""
