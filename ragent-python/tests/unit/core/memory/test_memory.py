"""
会话记忆管理单元测试

测试范围：
- SlidingWindowMemory: 加载、保存、滑动窗口、摘要压缩
- LLMSummaryGenerator: 摘要生成（mock LLM）
- Message / ConversationSummary 数据模型
"""

import json
import pytest
from datetime import datetime
from unittest.mock import AsyncMock

from ragent.core.memory.base import Message, ConversationSummary
from ragent.core.memory.sliding_window import SlidingWindowMemory
from ragent.core.memory.summary import LLMSummaryGenerator


class MockCacheService:
    """内存缓存服务 mock"""

    def __init__(self):
        self._store = {}

    async def get(self, key: str) -> str | None:
        return self._store.get(key)

    async def set(self, key: str, value: str, ttl: int | None = None):
        self._store[key] = value

    async def delete(self, key: str):
        self._store.pop(key, None)


@pytest.fixture
def cache():
    return MockCacheService()


@pytest.fixture
def memory(cache):
    return SlidingWindowMemory(
        cache_service=cache,
        max_messages=6,
        ttl_seconds=3600,
    )


class TestSlidingWindowMemory:
    """测试滑动窗口记忆"""

    @pytest.mark.asyncio
    async def test_load_empty(self, memory):
        """空记忆返回空列表"""
        messages = await memory.load("user1", "conv1")
        assert messages == []

    @pytest.mark.asyncio
    async def test_save_and_load(self, memory, cache):
        """保存后能够正确加载"""
        msg = Message(role="user", content="你好")
        await memory.save("user1", "conv1", [msg])

        messages = await memory.load("user1", "conv1")
        assert len(messages) == 1
        assert messages[0].role == "user"
        assert messages[0].content == "你好"

    @pytest.mark.asyncio
    async def test_save_multiple(self, memory):
        """保存多条消息"""
        messages = [
            Message(role="user", content="问题1"),
            Message(role="assistant", content="回答1"),
            Message(role="user", content="问题2"),
        ]
        await memory.save("user1", "conv1", messages)

        loaded = await memory.load("user1", "conv1")
        assert len(loaded) == 3
        assert loaded[2].content == "问题2"

    @pytest.mark.asyncio
    async def test_sliding_window(self, memory):
        """滑动窗口：超过 max_messages 时丢弃早期消息"""
        messages = [Message(role="user", content=f"消息{i}") for i in range(10)]
        await memory.save("user1", "conv1", messages)

        loaded = await memory.load("user1", "conv1")
        # max_messages=6，应该只保留最近 6 条
        assert len(loaded) == 6
        assert loaded[0].content == "消息4"
        assert loaded[-1].content == "消息9"

    @pytest.mark.asyncio
    async def test_summary_message(self, memory, cache):
        """保存摘要后，加载时第一条是系统摘要消息"""
        # 先保存一些消息
        messages = [
            Message(role="user", content="问题1"),
            Message(role="assistant", content="回答1"),
        ]
        await memory.save("user1", "conv1", messages)

        # 保存摘要
        summary = ConversationSummary(content="用户询问产品功能", message_count=2)
        await memory.save_summary("user1", "conv1", summary)

        loaded = await memory.load("user1", "conv1")
        assert len(loaded) >= 1
        assert loaded[0].role == "system"
        assert "历史对话摘要" in loaded[0].content
        assert "用户询问产品功能" in loaded[0].content

    @pytest.mark.asyncio
    async def test_clear(self, memory, cache):
        """清空记忆"""
        await memory.save("user1", "conv1", [Message(role="user", content="测试")])
        await memory.clear("user1", "conv1")

        loaded = await memory.load("user1", "conv1")
        assert loaded == []

    @pytest.mark.asyncio
    async def test_get_message_count(self, memory):
        """获取消息数量"""
        assert await memory.get_message_count("user1", "conv1") == 0

        await memory.save("user1", "conv1", [
            Message(role="user", content="1"),
            Message(role="assistant", content="2"),
        ])
        assert await memory.get_message_count("user1", "conv1") == 2

    @pytest.mark.asyncio
    async def test_load_with_summary_and_messages(self, memory, cache):
        """同时加载摘要和最近消息"""
        # 保存 4 条消息
        for i in range(4):
            await memory.save("user1", "conv1", [Message(role="user", content=f"消息{i}")])

        # 保存摘要（会保留最近 2 条）
        summary = ConversationSummary(content="摘要内容", message_count=4)
        await memory.save_summary("user1", "conv1", summary)

        loaded = await memory.load("user1", "conv1")
        # 1 条摘要 + 2 条消息
        assert len(loaded) == 3
        assert loaded[0].role == "system"
        assert loaded[1].content == "消息2"
        assert loaded[2].content == "消息3"


class TestLLMSummaryGenerator:
    """测试 LLM 摘要生成器"""

    @pytest.mark.asyncio
    async def test_generate_summary(self):
        """成功生成摘要"""
        mock_client = AsyncMock()
        mock_client.chat.return_value = "用户询问产品价格和购买方式"

        generator = LLMSummaryGenerator(chat_client=mock_client)
        messages = [
            Message(role="user", content="这个产品多少钱？"),
            Message(role="assistant", content="售价 199 元"),
            Message(role="user", content="在哪里买？"),
        ]

        summary = await generator.generate(messages)

        assert summary is not None
        assert summary.content == "用户询问产品价格和购买方式"
        assert summary.message_count == 3
        mock_client.chat.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_empty_messages(self):
        """空消息列表返回 None"""
        mock_client = AsyncMock()
        generator = LLMSummaryGenerator(chat_client=mock_client)

        summary = await generator.generate([])
        assert summary is None

    @pytest.mark.asyncio
    async def test_generate_failure(self):
        """LLM 调用失败返回 None"""
        mock_client = AsyncMock()
        mock_client.chat.side_effect = Exception("API 错误")

        generator = LLMSummaryGenerator(chat_client=mock_client)
        messages = [Message(role="user", content="测试")]

        summary = await generator.generate(messages)
        assert summary is None

    @pytest.mark.asyncio
    async def test_should_summarize(self):
        """判断是否需要摘要"""
        mock_client = AsyncMock()
        generator = LLMSummaryGenerator(chat_client=mock_client)

        # 低于阈值
        messages = [Message(role="user", content="1") for _ in range(5)]
        assert await generator.should_summarize(messages, threshold=8) is False

        # 达到阈值
        messages = [Message(role="user", content="1") for _ in range(10)]
        assert await generator.should_summarize(messages, threshold=8) is True


class TestMessageModel:
    """测试 Message 数据模型"""

    def test_message_creation(self):
        """创建消息"""
        msg = Message(role="user", content="你好")
        assert msg.role == "user"
        assert msg.content == "你好"
        assert isinstance(msg.timestamp, datetime)
        assert msg.metadata == {}

    def test_message_with_metadata(self):
        """带元数据的消息"""
        msg = Message(
            role="assistant",
            content="回答",
            metadata={"model": "gpt-4", "tokens": 50},
        )
        assert msg.metadata["model"] == "gpt-4"
