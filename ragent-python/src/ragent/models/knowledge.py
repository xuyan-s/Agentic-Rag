from sqlalchemy import Column, String, Text, DateTime, func, Integer
from ragent.models.base import Base
from datetime import datetime


class KnowledgeBase(Base):
    __tablename__ = "knowledge_bases"

    id = Column(String(64), primary_key=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    user_id = Column(String(64), nullable=False, index=True)
    document_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow, server_default=func.now())
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, server_default=func.now())


class Document(Base):
    __tablename__ = "documents"

    id = Column(String(64), primary_key=True)
    knowledge_base_id = Column(String(64), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    file_url = Column(String(1024))
    file_size = Column(Integer)
    status = Column(String(50), default="pending")
    created_at = Column(DateTime, default=datetime.utcnow, server_default=func.now())
