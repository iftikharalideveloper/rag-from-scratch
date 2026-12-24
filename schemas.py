from pydantic import BaseModel, Field


class RAGResponse(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    is_refusal: bool