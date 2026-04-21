from sqlalchemy import Column, String, Text, DateTime, func, Float, Integer
from ragent.models.base import Base
from datetime import datetime


class TraceRecord(Base):
    __tablename__ = "trace_records"

    id = Column(String(64), primary_key=True)
    trace_id = Column(String(64), nullable=False, index=True)
    conversation_id = Column(String(64), index=True)
    node_name = Column(String(100), nullable=False)
    duration_ms = Column(Float)
    status = Column(String(50))
    metadata_json = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow, server_default=func.now())
