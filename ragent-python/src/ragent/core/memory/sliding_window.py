"""
滑动窗口记忆 + 摘要压缩

实现策略：
1. 保留最近 N 轮对话（默认 4 轮 = 8 条消息）
2. 当消息数超过阈值时，调用 LLM 生成摘要
3. 摘要替换早期消息，减少 Token 消耗
4. 存储在 Redis 中，支持 TTL 过期
"""

import json
import logging
from typing import Optional

from ragent.core.memory.base import ConversationMemory, Message, ConversationSummary
from ragent.infra.cache.base import CacheService

logger = logging.getLogger(__name__)


class SlidingWindowMemory:
    """
    滑动窗口记忆实现

    管理用户对话历史，采用"摘要 + 最近消息"的混合策略：
    - 消息数 <= max_messages：直接返回全部消息
    - 消息数 > max_messages：生成摘要，保留最近消息

    Redis 存储结构（JSON 序列化）：
    {
        "messages": [{"role": "...", "content": "...", "timestamp": "..."}],
        "summary": {"content": "...", "message_count": N, "created_at": "..."}
    }
    """

    def __init__(
        self,
        cache_service: CacheService,
        max_messages: int = 8,
        max_rounds: int = 4,
        ttl_seconds: int = 1800,
        prefix: str = "memory",
    ):
        """
        初始化滑动窗口记忆

        Args:
            cache_service: 缓存服务（Redis）
            max_messages: 最大保留消息数（默认 8 条 = 4 轮对话）
            max_rounds: 最大保留轮数（仅用于日志展示）
            ttl_seconds: Redis TTL（秒），默认 30 分钟
            prefix: Redis Key 前缀
        """
        self.cache = cache_service
        self.max_messages = max_messages
        self.max_rounds = max_rounds
        self.ttl_seconds = ttl_seconds
        self.prefix = prefix

    def _make_key(self, user_id: str, conversation_id: str) -> str:
        """构建 Redis Key"""
        return f"{self.prefix}:{user_id}:{conversation_id}"

    async def load(self, user_id: str, conversation_id: str) -> list[Message]:
        """
        加载会话历史

        从 Redis 读取，如果存在摘要则返回 [摘要消息] + [最近消息]，
        否则返回全部消息。

        Args:
            user_id: 用户唯一标识
            conversation_id: 会话唯一标识

        Returns:
            消息列表，第一条可能是系统摘要消息
        """
        key = self._make_key(user_id, conversation_id)
        data = await self.cache.get(key)

        if not data:
            logger.debug("memory_miss: user=%s conv=%s", user_id, conversation_id)
            return []

        try:
            parsed = json.loads(data)
            messages = []

            # 如果有摘要，先添加摘要作为系统消息
            summary_data = parsed.get("summary")
            if summary_data:
                summary = ConversationSummary(
                    content=summary_data["content"],
                    message_count=summary_data["message_count"],
                )
                messages.append(Message(
                    role="system",
                    content=f"[历史对话摘要] {summary.content}",
                    metadata={"is_summary": True, "message_count": summary.message_count},
                ))

            # 添加最近消息
            for msg_data in parsed.get("messages", []):
                messages.append(Message(
                    role=msg_data["role"],
                    content=msg_data["content"],
                    metadata=msg_data.get("metadata", {}),
                ))

            logger.debug(
                "memory_load: user=%s conv=%s messages=%d",
                user_id, conversation_id, len(messages),
            )
            return messages

        except (json.JSONDecodeError, KeyError) as e:
            logger.error("memory_parse_error: %s", e)
            return []

    async def save(self, user_id: str, conversation_id: str, messages: list[Message]):
        """
        保存消息到会话

        将新消息追加到已有历史中。如果消息总数超过 max_messages：
        - 有摘要时：直接丢弃超出窗口的最早消息（已压缩部分不再重复压缩）
        - 无摘要时：直接丢弃超出窗口的最早消息（**不**自动触发压缩）

        注意：本方法**不**自动调用 LLM 生成摘要。压缩逻辑由外部调用者决定：
        1. 外部判断是否需要压缩（超过阈值）
        2. 外部调用 generate() 生成摘要
        3. 外部调用 save_summary() 保存摘要

        Args:
            user_id: 用户唯一标识
            conversation_id: 会话唯一标识
            messages: 要追加的消息列表
        """
        key = self._make_key(user_id, conversation_id)

        # 读取现有数据
        existing_data = await self.cache.get(key)
        if existing_data:
            try:
                parsed = json.loads(existing_data)
            except json.JSONDecodeError:
                parsed = {"messages": [], "summary": None}
        else:
            parsed = {"messages": [], "summary": None}

        # 追加新消息
        for msg in messages:
            parsed["messages"].append({
                "role": msg.role,
                "content": msg.content,
                "metadata": msg.metadata,
            })

        # 滑动窗口：只保留最近 max_messages 条
        if len(parsed["messages"]) > self.max_messages:
            # 如果有摘要，直接丢弃早期消息
            if parsed.get("summary"):
                parsed["messages"] = parsed["messages"][-self.max_messages:]
            else:
                # 没有摘要时，保留最近消息，但记录警告
                dropped = len(parsed["messages"]) - self.max_messages
                parsed["messages"] = parsed["messages"][-self.max_messages:]
                logger.warning(
                    "memory_window_dropped: user=%s conv=%s dropped=%d",
                    user_id, conversation_id, dropped,
                )

        # 写入 Redis
        await self.cache.set(key, json.dumps(parsed, ensure_ascii=False), self.ttl_seconds)
        logger.debug(
            "memory_save: user=%s conv=%s total_messages=%d",
            user_id, conversation_id, len(parsed["messages"]),
        )

    async def save_summary(
        self,
        user_id: str,
        conversation_id: str,
        summary: ConversationSummary,
    ):
        """
        保存会话摘要并压缩消息

        将摘要写入 Redis，并清空已被摘要覆盖的早期消息。
        通常由外部 LLM 服务生成摘要后调用。

        Args:
            user_id: 用户唯一标识
            conversation_id: 会话唯一标识
            summary: 会话摘要对象
        """
        key = self._make_key(user_id, conversation_id)

        existing_data = await self.cache.get(key)
        if existing_data:
            try:
                parsed = json.loads(existing_data)
            except json.JSONDecodeError:
                parsed = {"messages": [], "summary": None}
        else:
            parsed = {"messages": [], "summary": None}

        # 保存摘要，并清空早期消息（只保留最近一轮）
        parsed["summary"] = {
            "content": summary.content,
            "message_count": summary.message_count,
        }
        parsed["messages"] = parsed["messages"][-2:]  # 保留最近一轮（user + assistant）

        await self.cache.set(key, json.dumps(parsed, ensure_ascii=False), self.ttl_seconds)
        logger.info(
            "memory_summary_saved: user=%s conv=%s summary_len=%d remaining_messages=%d",
            user_id, conversation_id, len(summary.content), len(parsed["messages"]),
        )

    async def clear(self, user_id: str, conversation_id: str):
        """清空会话记忆"""
        key = self._make_key(user_id, conversation_id)
        await self.cache.delete(key)
        logger.info("memory_cleared: user=%s conv=%s", user_id, conversation_id)

    async def get_message_count(self, user_id: str, conversation_id: str) -> int:
        """获取当前会话消息数量"""
        key = self._make_key(user_id, conversation_id)
        data = await self.cache.get(key)
        if not data:
            return 0
        try:
            parsed = json.loads(data)
            return len(parsed.get("messages", []))
        except json.JSONDecodeError:
            return 0
