from pydantic import BaseModel, Field
from typing import Optional


class TraceResponse(BaseModel):
    trace_id: str
    nodes: list[dict]
    total_duration_ms: float


class TraceNodeResponse(BaseModel):
    node_name: str
    duration_ms: float
    status: str
    metadata: Optional[dict] = None
