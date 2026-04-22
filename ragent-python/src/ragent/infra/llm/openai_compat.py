"""
OpenAI 兼容 LLM 客户端实现

支持所有兼容 OpenAI API 格式的服务商（如阿里云 DashScope、Ollama 等）。
"""

import os
from typing import AsyncGenerator

from openai import AsyncOpenAI
from ragent.infra.llm.base import ChatClient


class OpenAICompatChatClient(ChatClient):
    """
    OpenAI 兼容聊天客户端
    
    支持所有兼容 OpenAI API 格式的服务商。
    """
    
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 3,
    ):
        """
        初始化 OpenAI 兼容客户端
        
        Args:
            api_key: API 密钥
            base_url: API 基础 URL
            model: 模型名称
            timeout: 请求超时时间（秒）
            max_retries: 最大重试次数
        """
        self.model = model
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )
    
    async def chat(self, messages: list, **kwargs) -> str:
        """
        同步对话（非流式）
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Returns:
            模型回复的文本内容
        """
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=kwargs.get("max_tokens", 4096),
            temperature=kwargs.get("temperature", 0.7),
            **{k: v for k, v in kwargs.items() if k not in ["max_tokens", "temperature"]},
        )
        
        if response.choices and len(response.choices) > 0:
            return response.choices[0].message.content or ""
        return ""
    
    async def chat_stream(self, messages: list, **kwargs) -> AsyncGenerator[str, None]:
        """
        流式对话
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Yields:
            逐块返回模型生成的文本
        """
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=kwargs.get("max_tokens", 4096),
            temperature=kwargs.get("temperature", 0.7),
            stream=True,
            **{k: v for k, v in kwargs.items() if k not in ["max_tokens", "temperature", "stream"]},
        )
        
        async for chunk in stream:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
