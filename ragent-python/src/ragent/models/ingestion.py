from sqlalchemy import Column, String, Text, DateTime, func, Integer, Float
from ragent.models.base import Base
from datetime import datetime


class IngestionTask(Base):
    __tablename__ = "ingestion_tasks"

    id = Column(String(64), primary_key=True)
    knowledge_base_id = Column(String(64), nullable=False, index=True)
    document_id = Column(String(64), nullable=False)
    status = Column(String(50), default="pending")
    progress = Column(Float, default=0.0)
    error_message = Column(Text)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow, server_default=func.now())
