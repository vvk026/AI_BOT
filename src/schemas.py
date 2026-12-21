from typing import List, Literal

from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    title: str = Field(..., min_length=1)
    key_topics: List[str] = Field(default_factory=list)
    action_items: List[str] = Field(default_factory=list)
    obligations: List[str] = Field(default_factory=list)
    risk_level: Literal["Low", "Medium", "High"]
    risk_reason: str = Field(..., min_length=1)


class RetrievedSource(BaseModel):
    chunk_id: str
    document_name: str
    page_number: int
    content: str
    score: float
