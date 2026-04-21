from pydantic import BaseModel, Field
from typing import Optional


class IntentTreeCreate(BaseModel):
    name: str
    parent_id: Optional[str] = None
    confidence_threshold: float = Field(default=0.6, ge=0, le=1)


class IntentTreeResponse(BaseModel):
    id: str
    name: str
    parent_id: Optional[str]
    children: list["IntentTreeResponse"] = Field(default_factory=list)
