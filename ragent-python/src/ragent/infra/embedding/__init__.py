"""
Embedding 基础设施模块

提供文本向量化功能。
"""

from ragent.infra.embedding.base import EmbeddingService
from ragent.infra.embedding.factory import (
    create_embedding_service,
    create_default_embedding_service,
    get_embedding_service,
    set_embedding_service,
)

__all__ = [
    "EmbeddingService",
    "create_embedding_service",
    "create_default_embedding_service",
    "get_embedding_service",
    "set_embedding_service",
]
