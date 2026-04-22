"""
Embedding 服务工厂和路由

根据配置创建对应的 Embedding 服务实例，支持多供应商路由。
"""

from typing import Optional

from ragent.config.settings import settings
from ragent.infra.embedding.base import EmbeddingService


def create_embedding_service(
    provider: str = "openai",
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    dimension: int = 1024,
    **kwargs
) -> EmbeddingService:
    """
    创建 Embedding 服务
    
    Args:
        provider: 提供商名称（openai / local）
        api_key: API 密钥
        base_url: API 基础 URL
        model: 模型名称
        dimension: 向量维度
        **kwargs: 其他参数
        
    Returns:
        EmbeddingService 实例
    """
    # 目前所有提供商都使用 OpenAI 兼容格式
    from ragent.infra.embedding.openai_compat import OpenAICompatEmbeddingService
    
    return OpenAICompatEmbeddingService(
        api_key=api_key,
        base_url=base_url,
        model=model,
        dimension=dimension,
        **kwargs
    )


def create_default_embedding_service() -> EmbeddingService:
    """创建默认 Embedding 服务（使用配置中的参数）"""
    return create_embedding_service(
        provider="openai",
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        model=settings.embedding_model,
        dimension=settings.embedding_dimension,
    )


# 全局单例
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """获取全局 Embedding 服务实例"""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = create_default_embedding_service()
    return _embedding_service


def set_embedding_service(service: EmbeddingService):
    """设置 Embedding 服务实例"""
    global _embedding_service
    _embedding_service = service
