from pydantic import BaseModel, Field
from typing import Optional


class IngestionRequest(BaseModel):
    knowledge_base_id: str
    file_url: Optional[str] = None
    file_content: Optional[str] = None


class IngestionStatus(BaseModel):
    task_id: str
    status: str
    progress: float
