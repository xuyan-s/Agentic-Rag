"""
Rerank 服务工厂

根据配置创建对应的 Rerank 服务实例。
"""

from typing import Optional

from ragent.config.settings import settings
from ragent.infra.rerank.base import RerankService


def create_rerank_service(
    provider: str = "openai",
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    **kwargs
) -> RerankService:
    """
    创建 Rerank 服务
    
    Args:
        provider: 提供商名称（openai / cohere / local）
        api_key: API 密钥
        base_url: API 基础 URL
        model: 模型名称
        **kwargs: 其他参数
        
    Returns:
        RerankService 实例
    """
    from ragent.infra.rerank.openai_compat import OpenAICompatRerankService
    
    return OpenAICompatRerankService(
        api_key=api_key,
        base_url=base_url,
        model=model,
        **kwargs
    )


def create_default_rerank_service() -> RerankService:
    """创建默认 Rerank 服务（使用配置中的参数）"""
    return create_rerank_service(
        provider="openai",
        api_key=settings.rerank_api_key,
        base_url=settings.rerank_base_url,
        model=settings.rerank_model,
    )


# 全局单例
_rerank_service: Optional[RerankService] = None


def get_rerank_service() -> RerankService:
    """获取全局 Rerank 服务实例"""
    global _rerank_service
    if _rerank_service is None:
        _rerank_service = create_default_rerank_service()
    return _rerank_service


def set_rerank_service(service: RerankService):
    """设置 Rerank 服务实例"""
    global _rerank_service
    _rerank_service = service
