"""
多路检索引擎单元测试

测试检索引擎的通道编排、结果合并和后处理链。
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from ragent.core.retrieve.base import (
    RetrievedChunk,
    SearchContext,
    SearchChannelResult,
)
from ragent.core.retrieve.engine import MultiChannelRetrievalEngine


def _make_chunk(id: str, content: str, score: float = 0.9, source: str = "") -> RetrievedChunk:
    return RetrievedChunk(id=id, content=content, score=score, source=source)


def _make_context(query: str = "测试查询", **kwargs) -> SearchContext:
    return SearchContext(query=query, **kwargs)


class FakeChannel:
    def __init__(self, name: str, chunks: list[RetrievedChunk], enabled: bool = True):
        self.name = name
        self._chunks = chunks
        self._enabled = enabled

    def is_enabled(self, context: SearchContext) -> bool:
        return self._enabled

    async def search(self, context: SearchContext) -> SearchChannelResult:
        return SearchChannelResult(channel_name=self.name, chunks=self._chunks)


class FakePostProcessor:
    def __init__(self, name: str, order: int, transform=None):
        self.name = name
        self.order = order
        self._transform = transform

    async def process(self, results: list[RetrievedChunk], context: SearchContext) -> list[RetrievedChunk]:
        if self._transform:
            return self._transform(results)
        return results


class TestMultiChannelRetrievalEngine:

    def test_register_channel(self):
        engine = MultiChannelRetrievalEngine()
        channel = FakeChannel("ch1", [])
        engine.register_channel(channel)
        assert len(engine.channels) == 1
        assert engine.channels[0].name == "ch1"

    def test_register_postprocessor_sorted_by_order(self):
        engine = MultiChannelRetrievalEngine()
        p1 = FakePostProcessor("rerank", order=2)
        p2 = FakePostProcessor("dedup", order=1)
        engine.register_postprocessor(p1)
        engine.register_postprocessor(p2)
        assert engine.postprocessors[0].name == "dedup"
        assert engine.postprocessors[1].name == "rerank"

    @pytest.mark.asyncio
    async def test_retrieve_single_channel(self):
        chunks = [_make_chunk("1", "内容A"), _make_chunk("2", "内容B")]
        engine = MultiChannelRetrievalEngine(
            channels=[FakeChannel("ch1", chunks)]
        )
        context = _make_context()
        results = await engine.retrieve(context)
        assert len(results) == 2
        assert results[0].content == "内容A"

    @pytest.mark.asyncio
    async def test_retrieve_multiple_channels_merge(self):
        ch1_chunks = [_make_chunk("1", "内容A", source="ch1")]
        ch2_chunks = [_make_chunk("2", "内容B", source="ch2")]
        engine = MultiChannelRetrievalEngine(
            channels=[
                FakeChannel("ch1", ch1_chunks),
                FakeChannel("ch2", ch2_chunks),
            ]
        )
        context = _make_context()
        results = await engine.retrieve(context)
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_retrieve_disabled_channel_skipped(self):
        chunks = [_make_chunk("1", "内容A", source="enabled")]
        engine = MultiChannelRetrievalEngine(
            channels=[
                FakeChannel("enabled", chunks, enabled=True),
                FakeChannel("disabled", [_make_chunk("2", "内容B")], enabled=False),
            ]
        )
        context = _make_context()
        results = await engine.retrieve(context)
        assert len(results) == 1
        assert results[0].source == "enabled"

    @pytest.mark.asyncio
    async def test_retrieve_no_enabled_channels(self):
        engine = MultiChannelRetrievalEngine(
            channels=[FakeChannel("ch1", [], enabled=False)]
        )
        context = _make_context()
        results = await engine.retrieve(context)
        assert results == []

    @pytest.mark.asyncio
    async def test_retrieve_with_postprocessor(self):
        chunks = [_make_chunk("1", "内容A"), _make_chunk("2", "内容B")]
        keep_first = lambda results: results[:1]
        engine = MultiChannelRetrievalEngine(
            channels=[FakeChannel("ch1", chunks)],
            postprocessors=[FakePostProcessor("trim", order=1, transform=keep_first)],
        )
        context = _make_context()
        results = await engine.retrieve(context)
        assert len(results) == 1
        assert results[0].content == "内容A"

    @pytest.mark.asyncio
    async def test_retrieve_channel_error_continues(self):
        class ErrorChannel:
            name = "error_ch"
            def is_enabled(self, ctx): return True
            async def search(self, ctx):
                raise RuntimeError("连接失败")

        good_chunks = [_make_chunk("1", "内容A", source="good")]
        engine = MultiChannelRetrievalEngine(
            channels=[ErrorChannel(), FakeChannel("good", good_chunks)]
        )
        context = _make_context()
        results = await engine.retrieve(context)
        assert len(results) == 1
        assert results[0].source == "good"

    @pytest.mark.asyncio
    async def test_retrieve_postprocessor_error_continues(self):
        chunks = [_make_chunk("1", "内容A")]

        class ErrorProcessor:
            name = "error_pp"
            order = 1
            async def process(self, results, context):
                raise RuntimeError("处理失败")

        engine = MultiChannelRetrievalEngine(
            channels=[FakeChannel("ch1", chunks)],
            postprocessors=[ErrorProcessor()],
        )
        context = _make_context()
        results = await engine.retrieve(context)
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_retrieve_empty_results(self):
        engine = MultiChannelRetrievalEngine(
            channels=[FakeChannel("ch1", [])]
        )
        context = _make_context()
        results = await engine.retrieve(context)
        assert results == []
