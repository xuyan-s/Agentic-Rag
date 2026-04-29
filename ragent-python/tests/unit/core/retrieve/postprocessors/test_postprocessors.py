"""
后处理器单元测试

测试 SimHash 去重和 Rerank 重排序。
"""

import pytest
from unittest.mock import AsyncMock

from ragent.core.retrieve.base import RetrievedChunk, SearchContext
from ragent.core.retrieve.postprocessors.dedup import DedupPostProcessor, SimHash
from ragent.core.retrieve.postprocessors.rerank import RerankPostProcessor


def _make_chunk(id: str, content: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(id=id, content=content, score=score)


def _make_context(query: str = "测试查询") -> SearchContext:
    return SearchContext(query=query)


class TestSimHash:

    def test_same_text_same_hash(self):
        sh = SimHash()
        h1 = sh.compute("Hello world this is a test for simhash algorithm")
        h2 = sh.compute("Hello world this is a test for simhash algorithm")
        assert h1 == h2

    def test_similar_text_small_distance(self):
        sh = SimHash()
        base = "The quick brown fox jumps over the lazy dog in the forest on a sunny day"
        similar = "The quick brown fox jumps over the lazy cat in the forest on a sunny day"
        h1 = sh.compute(base)
        h2 = sh.compute(similar)
        distance = SimHash.hamming_distance(h1, h2)
        assert distance <= 10

    def test_different_text_large_distance(self):
        sh = SimHash()
        h1 = sh.compute("Python programming language for software development and data science")
        h2 = sh.compute("Quantum physics research in particle acceleration and wave mechanics")
        distance = SimHash.hamming_distance(h1, h2)
        assert distance > 5

    def test_empty_text(self):
        sh = SimHash()
        h = sh.compute("")
        assert h == 0

    def test_hamming_distance_same(self):
        assert SimHash.hamming_distance(0, 0) == 0
        assert SimHash.hamming_distance(0xFFFFFFFF, 0xFFFFFFFF) == 0

    def test_hamming_distance_different(self):
        assert SimHash.hamming_distance(0b0000, 0b1111) == 4


class TestDedupPostProcessor:

    @pytest.mark.asyncio
    async def test_removes_near_duplicates(self):
        processor = DedupPostProcessor(distance_threshold=10)
        base_text = "The quick brown fox jumps over the lazy dog in the forest on a sunny day with birds singing"
        similar_text = "The quick brown fox jumps over the lazy cat in the forest on a sunny day with birds singing"
        chunks = [
            _make_chunk("1", base_text, 0.95),
            _make_chunk("2", similar_text, 0.90),
            _make_chunk("3", "Completely different content about Python programming language", 0.85),
        ]
        ctx = _make_context()
        result = await processor.process(chunks, ctx)
        assert len(result) < len(chunks)
        assert result[0].id == "1"

    @pytest.mark.asyncio
    async def test_keeps_all_unique(self):
        processor = DedupPostProcessor(distance_threshold=3)
        chunks = [
            _make_chunk("1", "Python is a programming language used for web development", 0.95),
            _make_chunk("2", "Machine learning uses neural networks to process data", 0.90),
            _make_chunk("3", "The weather is sunny today and the birds are singing", 0.85),
        ]
        ctx = _make_context()
        result = await processor.process(chunks, ctx)
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_empty_input(self):
        processor = DedupPostProcessor()
        ctx = _make_context()
        result = await processor.process([], ctx)
        assert result == []

    @pytest.mark.asyncio
    async def test_keeps_higher_score_duplicate(self):
        processor = DedupPostProcessor(distance_threshold=10)
        base_text = "The quick brown fox jumps over the lazy dog in the forest on a sunny day with birds singing"
        similar_text = "The quick brown fox jumps over the lazy cat in the forest on a sunny day with birds singing"
        chunks = [
            _make_chunk("1", base_text, 0.80),
            _make_chunk("2", similar_text, 0.95),
        ]
        ctx = _make_context()
        result = await processor.process(chunks, ctx)
        assert len(result) == 1
        assert result[0].score == 0.95

    @pytest.mark.asyncio
    async def test_exact_duplicates_removed(self):
        processor = DedupPostProcessor()
        chunks = [
            _make_chunk("1", "完全相同的内容", 0.95),
            _make_chunk("2", "完全相同的内容", 0.90),
        ]
        ctx = _make_context()
        result = await processor.process(chunks, ctx)
        assert len(result) == 1
        assert result[0].score == 0.95


class TestRerankPostProcessor:

    @pytest.fixture
    def mock_rerank_service(self):
        service = AsyncMock()
        service.rerank = AsyncMock(return_value=[
            {"id": "2", "content": "内容B", "relevance_score": 0.95, "metadata": {}},
            {"id": "1", "content": "内容A", "relevance_score": 0.80, "metadata": {}},
        ])
        return service

    @pytest.mark.asyncio
    async def test_rerank_reorders(self, mock_rerank_service):
        processor = RerankPostProcessor(mock_rerank_service)
        chunks = [
            _make_chunk("1", "内容A", 0.90),
            _make_chunk("2", "内容B", 0.85),
        ]
        ctx = _make_context()
        result = await processor.process(chunks, ctx)
        assert len(result) == 2
        assert result[0].id == "2"
        assert result[0].score == 0.95

    @pytest.mark.asyncio
    async def test_rerank_with_top_n(self, mock_rerank_service):
        processor = RerankPostProcessor(mock_rerank_service, top_n=1)
        chunks = [
            _make_chunk("1", "内容A"),
            _make_chunk("2", "内容B"),
        ]
        ctx = _make_context()
        result = await processor.process(chunks, ctx)
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_rerank_empty_input(self, mock_rerank_service):
        processor = RerankPostProcessor(mock_rerank_service)
        ctx = _make_context()
        result = await processor.process([], ctx)
        assert result == []

    @pytest.mark.asyncio
    async def test_rerank_error_fallback(self):
        failing_service = AsyncMock()
        failing_service.rerank = AsyncMock(side_effect=RuntimeError("服务不可用"))
        processor = RerankPostProcessor(failing_service)
        chunks = [_make_chunk("1", "内容A")]
        ctx = _make_context()
        result = await processor.process(chunks, ctx)
        assert len(result) == 1
        assert result[0].id == "1"
