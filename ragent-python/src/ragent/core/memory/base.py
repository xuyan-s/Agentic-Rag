"""
会话记忆管理 - 协议与数据模型

定义 ConversationMemory 协议和 Message 数据模型，
为滑动窗口记忆和摘要压缩提供统一接口。
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable


@dataclass
class Message:
    """
    单条对话消息

    Attributes:
        role: 消息角色，"user" 或 "assistant"
        content: 消息内容
        timestamp: 消息时间戳，默认当前时间
        metadata: 额外元数据（如 token 数、模型名称等）
    """
    role: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)


@dataclass
class ConversationSummary:
    """
    会话摘要

    当对话轮数超过阈值时，通过 LLM 生成摘要，
    将历史对话压缩为一段摘要文本，减少 Token 消耗。

    Attributes:
        content: 摘要内容
        message_count: 摘要覆盖的消息数量
        created_at: 摘要生成时间
    """
    content: str
    message_count: int
    created_at: datetime = field(default_factory=datetime.now)


@runtime_checkable
class ConversationMemory(Protocol):
    """
    会话记忆协议

    实现此协议的类负责管理用户对话历史，包括：
    - 加载指定会话的历史消息
    - 保存新消息到会话
    - 支持滑动窗口和摘要压缩策略

    典型实现：
    - SlidingWindowMemory: 保留最近 N 轮，超限时生成摘要
    - RedisMemory: 基于 Redis 的分布式记忆存储
    """

    async def load(self, user_id: str, conversation_id: str) -> list[Message]:
        """
        加载会话历史消息

        Args:
            user_id: 用户唯一标识
            conversation_id: 会话唯一标识

        Returns:
            按时间排序的消息列表，可能包含摘要和最近消息
        """
        ...

    async def save(self, user_id: str, conversation_id: str, messages: list[Message]):
        """
        保存消息到会话

        Args:
            user_id: 用户唯一标识
            conversation_id: 会话唯一标识
            messages: 要保存的消息列表
        """
        ...

    async def clear(self, user_id: str, conversation_id: str):
        """
        清空会话记忆

        Args:
            user_id: 用户唯一标识
            conversation_id: 会话唯一标识
        """
        ...
