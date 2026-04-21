from pydantic import BaseModel, Field
from typing import Optional


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, description="User message")
    conversation_id: Optional[str] = Field(None, description="Conversation ID for continuity")
    knowledge_base_id: Optional[str] = Field(None, description="Target knowledge base ID")
    stream: bool = Field(default=False, description="Enable SSE streaming")


class ChatResponse(BaseModel):
    message_id: str
    content: str
    conversation_id: str
    sources: list[dict] = Field(default_factory=list)
    trace_id: Optional[str] = None
