"""
LLM 客户端工厂

根据配置创建对应的 LLM 客户端实例。
"""

from ragent.config.settings import settings
from ragent.infra.llm.base import ChatClient


def create_llm_client(
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    **kwargs
) -> ChatClient:
    """
    创建 LLM 客户端
    
    Args:
        provider: 提供商名称（anthropic / openai / ollama）
        api_key: API 密钥
        base_url: API 基础 URL
        model: 模型名称
        **kwargs: 其他参数（timeout, max_retries）
        
    Returns:
        ChatClient 实例
    """
    if provider == "anthropic":
        from ragent.infra.llm.anthropic_compat import AnthropicCompatChatClient
        return AnthropicCompatChatClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
            **kwargs
        )
    else:
        # openai, ollama, 或其他兼容 OpenAI 格式的服务商
        from ragent.infra.llm.openai_compat import OpenAICompatChatClient
        return OpenAICompatChatClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
            **kwargs
        )


def create_primary_client(**kwargs) -> ChatClient:
    """创建主模型客户端"""
    return create_llm_client(
        provider=settings.llm_primary_provider,
        api_key=settings.llm_primary_api_key,
        base_url=settings.llm_primary_base_url,
        model=settings.llm_primary_model,
        **kwargs
    )


def create_fallback_client(**kwargs) -> ChatClient:
    """创建降级模型客户端"""
    return create_llm_client(
        provider=settings.llm_fallback_provider,
        api_key=settings.llm_fallback_api_key,
        base_url=settings.llm_fallback_base_url,
        model=settings.llm_fallback_model,
        **kwargs
    )
