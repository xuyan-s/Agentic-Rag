"""
Anthropic 兼容 LLM 客户端实现

支持所有兼容 Anthropic API 格式的服务商（如 MiniMax、Claude 等）。
使用 anthropic SDK 进行调用，支持同步对话和流式对话两种模式。
"""

from typing import AsyncGenerator

from anthropic import AsyncAnthropic
from ragent.infra.llm.base import ChatClient


class AnthropicCompatChatClient(ChatClient):
    """
    Anthropic 兼容聊天客户端
    
    使用 Anthropic SDK 兼容模式调用 API。
    支持自动重试和错误处理。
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
        初始化 Anthropic 兼容客户端
        
        Args:
            api_key: API 密钥
            base_url: API 基础 URL
            model: 模型名称（如 MiniMax-M2.5、claude-sonnet-4-20250514）
            timeout: 请求超时时间（秒）
            max_retries: 最大重试次数
        """
        self.model = model
        self.client = AsyncAnthropic(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )
    
    async def chat(self, messages: list, **kwargs) -> str:
        """
        同步对话（非流式）
        
        Args:
            messages: 消息列表，格式为 [{"role": "user/assistant", "content": "..."}]
            **kwargs: 其他参数（temperature, max_tokens 等）
            
        Returns:
            模型回复的文本内容
        """
        # 将消息格式转换为 Anthropic 格式
        system_prompt, user_messages = self._convert_messages(messages)
        
        response = await self.client.messages.create(
            model=self.model,
            messages=user_messages,
            system=system_prompt,
            max_tokens=kwargs.get("max_tokens", 4096),
            temperature=kwargs.get("temperature", 0.7),
            **{k: v for k, v in kwargs.items() if k not in ["max_tokens", "temperature"]},
        )
        
        # 提取回复内容
        if response.content and len(response.content) > 0:
            return response.content[0].text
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
        system_prompt, user_messages = self._convert_messages(messages)
        
        async with self.client.messages.stream(
            model=self.model,
            messages=user_messages,
            system=system_prompt,
            max_tokens=kwargs.get("max_tokens", 4096),
            temperature=kwargs.get("temperature", 0.7),
            **{k: v for k, v in kwargs.items() if k not in ["max_tokens", "temperature"]},
        ) as stream:
            async for text in stream.text_stream:
                yield text
    
    def _convert_messages(self, messages: list) -> tuple[str | None, list[dict]]:
        """
        将标准消息格式转换为 Anthropic 格式
        
        Args:
            messages: 标准消息列表
            
        Returns:
            (system_prompt, user_messages) 元组
        """
        system_prompt = None
        converted = []
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                # Anthropic 使用独立的 system 参数
                system_prompt = content
            elif role in ["user", "assistant"]:
                converted.append({"role": role, "content": content})
        
        return system_prompt, converted
