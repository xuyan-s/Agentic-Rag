"""
问题重写器单元测试

测试范围：
- LLMRewriter: 重写、拆分、无需重写场景
- RewriteResult: 数据模型
"""

import pytest
from unittest.mock import AsyncMock

from ragent.core.rewrite.base import RewriteResult
from ragent.core.rewrite.llm_rewriter import LLMRewriter
from ragent.core.memory.base import Message


class TestRewriteResult:
    """测试重写结果数据模型"""

    def test_default_values(self):
        """默认值测试"""
        result = RewriteResult(original_query="测试")
        assert result.original_query == "测试"
        assert result.rewritten_queries == []
        assert result.is_rewritten is False
        assert result.is_split is False

    def test_rewritten(self):
        """重写后的结果"""
        result = RewriteResult(
            original_query="它多少钱",
            rewritten_queries=["iPhone 15 多少钱"],
            is_rewritten=True,
            reason="指代消解",
        )
        assert result.is_rewritten is True
        assert result.rewritten_queries[0] == "iPhone 15 多少钱"

    def test_split(self):
        """拆分后的结果"""
        result = RewriteResult(
            original_query="A和B的区别",
            rewritten_queries=["A是什么", "B是什么", "A和B的区别"],
            is_rewritten=True,
            is_split=True,
            reason="拆分为 3 个子问题",
        )
        assert result.is_split is True
        assert len(result.rewritten_queries) == 3


class TestLLMRewriter:
    """测试 LLM 重写器"""

    @pytest.fixture
    def rewriter(self):
        mock_client = AsyncMock()
        return LLMRewriter(chat_client=mock_client), mock_client

    @pytest.mark.asyncio
    async def test_no_rewrite_needed(self, rewriter):
        """无需重写的场景"""
        rw, client = rewriter
        # LLM 返回"无需修改"
        client.chat.return_value = "无需修改"

        result = await rw.rewrite("iPhone 15 多少钱？", {"history": []})

        assert result.is_rewritten is False
        assert result.rewritten_queries == ["iPhone 15 多少钱？"]

    @pytest.mark.asyncio
    async def test_rewrite_success(self, rewriter):
        """成功重写"""
        rw, client = rewriter
        client.chat.return_value = "iPhone 15 的价格是多少？"

        result = await rw.rewrite("它多少钱？", {"history": []})

        assert result.is_rewritten is True
        assert result.rewritten_queries == ["iPhone 15 的价格是多少？"]
        assert "指代" in result.reason or "补全" in result.reason

    @pytest.mark.asyncio
    async def test_split_query(self, rewriter):
        """查询拆分"""
        rw, client = rewriter
        # 第一次调用（重写）返回无需修改
        # 第二次调用（拆分）返回 JSON 数组
        client.chat.side_effect = [
            "无需修改",
            '["什么是RAG", "什么是Agent", "RAG和Agent的区别"]',
        ]

        # 使用较长的查询触发拆分
        result = await rw.rewrite(
            "请详细介绍一下RAG和Agent的区别和联系，以及它们各自的应用场景",
            {"history": [], "enable_split": True},
        )

        assert result.is_split is True
        assert len(result.rewritten_queries) == 3

    @pytest.mark.asyncio
    async def test_rewrite_failure_fallback(self, rewriter):
        """重写失败回退到原始查询"""
        rw, client = rewriter
        client.chat.side_effect = Exception("API 错误")

        result = await rw.rewrite("测试查询", {"history": []})

        assert result.is_rewritten is False
        assert result.rewritten_queries == ["测试查询"]

    @pytest.mark.asyncio
    async def test_parse_split_result_json(self, rewriter):
        """解析 JSON 拆分结果"""
        rw, _ = rewriter
        result = rw._parse_split_result(
            '["问题1", "问题2"]',
            "fallback",
        )
        assert result == ["问题1", "问题2"]

    @pytest.mark.asyncio
    async def test_parse_split_result_code_block(self, rewriter):
        """解析代码块中的 JSON"""
        rw, _ = rewriter
        result = rw._parse_split_result(
            '```json\n["A", "B"]\n```',
            "fallback",
        )
        assert result == ["A", "B"]

    @pytest.mark.asyncio
    async def test_parse_split_result_invalid(self, rewriter):
        """解析失败回退"""
        rw, _ = rewriter
        result = rw._parse_split_result(
            "不是 JSON 格式",
            "原始查询",
        )
        assert result == ["原始查询"]

    def test_is_no_rewrite_signal(self, rewriter):
        """检测无需重写信号"""
        rw, _ = rewriter
        assert rw._is_no_rewrite_signal("无需修改") is True
        assert rw._is_no_rewrite_signal("无需重写") is True
        assert rw._is_no_rewrite_signal("already complete") is True
        assert rw._is_no_rewrite_signal("iPhone 价格") is False
