"""
LLM 模型路由与降级机制

实现多模型自动切换：
- 优先使用主模型
- 主模型失败时自动降级到备用模型
- 集成熔断器保护，快速失败
"""

import structlog
from typing import AsyncGenerator, Optional

from ragent.infra.llm.base import ChatClient
from ragent.infra.llm.factory import create_primary_client, create_fallback_client
from ragent.common.circuit_breaker import CircuitBreaker, CircuitBreakerError

logger = structlog.get_logger()


class ModelRouter:
    """
    模型路由器
    
    管理主模型和降级模型的切换逻辑。
    集成熔断器实现快速失败和自动恢复。
    """
    
    def __init__(
        self,
        primary_client: Optional[ChatClient] = None,
        fallback_client: Optional[ChatClient] = None,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
    ):
        """
        初始化模型路由器
        
        Args:
            primary_client: 主模型客户端
            fallback_client: 降级模型客户端
            failure_threshold: 熔断器失败阈值
            recovery_timeout: 熔断器恢复超时（秒）
        """
        self.primary_client = primary_client or create_primary_client()
        self.fallback_client = fallback_client or create_fallback_client()
        
        # 为主模型创建熔断器
        self.circuit_breaker = CircuitBreaker(
            name="primary_llm",
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
        
        self._use_fallback = False
    
    async def chat(self, messages: list, **kwargs) -> str:
        """
        同步对话（自动降级）
        
        优先使用主模型，失败时自动切换到降级模型。
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Returns:
            模型回复内容
        """
        # 如果熔断器打开或已标记使用降级模型，直接使用降级模型
        if self.circuit_breaker.is_open or self._use_fallback:
            return await self._call_fallback(messages, **kwargs)
        
        try:
            # 通过熔断器调用主模型
            return await self.circuit_breaker.call(
                self.primary_client.chat,
                messages,
                **kwargs
            )
        except CircuitBreakerError:
            # 熔断器打开，使用降级模型
            logger.warning("circuit_breaker_open", msg="Using fallback model")
            return await self._call_fallback(messages, **kwargs)
        except Exception as e:
            # 主模型调用失败，记录日志并使用降级模型
            logger.error("primary_model_failed", error=str(e))
            return await self._call_fallback(messages, **kwargs)
    
    async def chat_stream(
        self,
        messages: list,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """
        流式对话（自动降级）
        
        优先使用主模型，失败时自动切换到降级模型。
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Yields:
            逐块返回模型生成的文本
        """
        # 如果熔断器打开或已标记使用降级模型，直接使用降级模型
        if self.circuit_breaker.is_open or self._use_fallback:
            async for chunk in self.fallback_client.chat_stream(messages, **kwargs):
                yield chunk
            return
        
        try:
            # 通过熔断器调用主模型
            async with self._stream_circuit_breaker():
                async for chunk in self.primary_client.chat_stream(messages, **kwargs):
                    self.circuit_breaker.record_success()
                    yield chunk
        except CircuitBreakerError:
            # 熔断器打开，使用降级模型
            logger.warning("circuit_breaker_open", msg="Using fallback model for stream")
            async for chunk in self.fallback_client.chat_stream(messages, **kwargs):
                yield chunk
        except Exception as e:
            # 主模型调用失败，使用降级模型
            logger.error("primary_model_stream_failed", error=str(e))
            async for chunk in self.fallback_client.chat_stream(messages, **kwargs):
                yield chunk
    
    async def _call_fallback(self, messages: list, **kwargs) -> str:
        """调用降级模型"""
        try:
            result = await self.fallback_client.chat(messages, **kwargs)
            self._use_fallback = True
            logger.info("fallback_model_success")
            return result
        except Exception as e:
            logger.error("fallback_model_failed", error=str(e))
            raise
    
    async def _stream_circuit_breaker(self):
        """流式调用的熔断器上下文管理器"""
        try:
            yield
        except Exception as e:
            self.circuit_breaker.record_failure()
            raise
    
    def reset(self):
        """重置路由器状态"""
        self.circuit_breaker.reset()
        self._use_fallback = False
    
    def get_status(self) -> dict:
        """获取路由器状态"""
        return {
            "use_fallback": self._use_fallback,
            "circuit_breaker": self.circuit_breaker.get_stats(),
        }


# 全局单例
model_router: Optional[ModelRouter] = None


def get_model_router() -> ModelRouter:
    """获取全局模型路由器实例"""
    global model_router
    if model_router is None:
        model_router = ModelRouter()
    return model_router
