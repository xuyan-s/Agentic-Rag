"""
首包探测缓冲（First Token Buffer）

用于流式对话场景：
- 在返回流式响应前，先等待首包到达
- 如果首包超时，快速切换到降级模型
- 避免用户长时间等待无响应
"""

import asyncio
from typing import AsyncGenerator, Optional

import structlog

logger = structlog.get_logger()


class FirstTokenTimeoutError(Exception):
    """首包超时异常"""
    pass


async def stream_with_first_token_buffer(
    stream_func,
    messages: list,
    timeout_seconds: float = 5.0,
    **kwargs
) -> AsyncGenerator[str, None]:
    """
    带首包探测的流式调用
    
    工作流程：
    1. 启动流式调用
    2. 等待首包到达（最多等待 timeout_seconds）
    3. 如果超时，抛出 FirstTokenTimeoutError
    4. 如果首包到达，开始返回所有缓冲的数据和后续流
    
    Args:
        stream_func: 流式调用函数
        messages: 消息列表
        timeout_seconds: 首包超时时间（秒）
        **kwargs: 其他参数
        
    Yields:
        模型生成的文本块
        
    Raises:
        FirstTokenTimeoutError: 首包超时
    """
    # 创建一个队列用于存储流式数据
    buffer = asyncio.Queue()
    first_token_received = asyncio.Event()
    stream_completed = asyncio.Event()
    stream_error = None
    
    async def consume_stream():
        """后台消费流并放入缓冲区"""
        nonlocal stream_error
        try:
            async for chunk in stream_func(messages, **kwargs):
                await buffer.put(chunk)
                # 第一次收到数据时触发事件
                if not first_token_received.is_set():
                    first_token_received.set()
        except Exception as e:
            stream_error = e
        finally:
            stream_completed.set()
    
    # 启动后台任务消费流
    consume_task = asyncio.create_task(consume_stream())
    
    try:
        # 等待首包到达
        await asyncio.wait_for(first_token_received.wait(), timeout=timeout_seconds)
        
        # 首包已到达，开始返回数据
        while not stream_completed.is_set() or not buffer.empty():
            try:
                # 非阻塞获取数据
                chunk = buffer.get_nowait()
                yield chunk
            except asyncio.QueueEmpty:
                # 队列为空，短暂等待
                await asyncio.sleep(0.01)
        
        # 处理剩余数据
        while not buffer.empty():
            chunk = buffer.get_nowait()
            yield chunk
        
        # 如果流中有错误，重新抛出
        if stream_error:
            raise stream_error
            
    except asyncio.TimeoutError:
        # 首包超时，取消后台任务
        consume_task.cancel()
        try:
            await consume_task
        except asyncio.CancelledError:
            pass
        
        logger.error(
            "first_token_timeout",
            timeout_seconds=timeout_seconds,
        )
        raise FirstTokenTimeoutError(
            f"First token not received within {timeout_seconds}s"
        )
    finally:
        # 确保后台任务被清理
        if not consume_task.done():
            consume_task.cancel()
            try:
                await consume_task
            except asyncio.CancelledError:
                pass


async def chat_stream_with_fallback(
    primary_stream_func,
    fallback_stream_func,
    messages: list,
    first_token_timeout: float = 5.0,
    **kwargs
) -> AsyncGenerator[str, None]:
    """
    带首包探测和自动降级的流式对话
    
    如果主模型首包超时，自动切换到降级模型。
    
    Args:
        primary_stream_func: 主模型流式调用函数
        fallback_stream_func: 降级模型流式调用函数
        messages: 消息列表
        first_token_timeout: 首包超时时间（秒）
        **kwargs: 其他参数
        
    Yields:
        模型生成的文本块
    """
    try:
        # 尝试使用主模型
        async for chunk in stream_with_first_token_buffer(
            primary_stream_func,
            messages,
            timeout_seconds=first_token_timeout,
            **kwargs
        ):
            yield chunk
    except FirstTokenTimeoutError:
        # 首包超时，切换到降级模型
        logger.warning("primary_stream_timeout", msg="Switching to fallback model")
        async for chunk in fallback_stream_func(messages, **kwargs):
            yield chunk
    except Exception as e:
        # 其他错误，也切换到降级模型
        logger.error("primary_stream_error", error=str(e))
        async for chunk in fallback_stream_func(messages, **kwargs):
            yield chunk
