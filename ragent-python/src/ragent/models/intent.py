from sqlalchemy import Column, String, Text, DateTime, func, Integer, ForeignKey
from ragent.models.base import Base
from datetime import datetime


class IntentNode(Base):
    __tablename__ = "intent_nodes"

    id = Column(String(64), primary_key=True)
    name = Column(String(255), nullable=False)
    parent_id = Column(String(64), ForeignKey("intent_nodes.id"))
    description = Column(Text)
    confidence_threshold = Column(Integer, default=60)
    sort_order = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow, server_default=func.now())
