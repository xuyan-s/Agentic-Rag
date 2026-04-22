"""
LLM 基础设施模块

提供 LLM 模型调用、路由、熔断、健康检查等功能。
"""

from ragent.infra.llm.base import ChatClient
from ragent.infra.llm.factory import create_llm_client, create_primary_client, create_fallback_client
from ragent.infra.llm.router import ModelRouter, get_model_router
from ragent.infra.llm.health import ModelHealthManager, get_health_manager
from ragent.infra.llm.first_token_buffer import (
    stream_with_first_token_buffer,
    chat_stream_with_fallback,
    FirstTokenTimeoutError,
)

__all__ = [
    "ChatClient",
    "create_llm_client",
    "create_primary_client",
    "create_fallback_client",
    "ModelRouter",
    "get_model_router",
    "ModelHealthManager",
    "get_health_manager",
    "stream_with_first_token_buffer",
    "chat_stream_with_fallback",
    "FirstTokenTimeoutError",
]
