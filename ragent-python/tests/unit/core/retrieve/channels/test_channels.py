"""
检索通道单元测试

测试意图定向、全局向量、BM25 关键词三个检索通道。
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from ragent.core.retrieve.base import SearchContext, RetrievedChunk
from ragent.core.retrieve.channels.intent_directed import IntentDirectedSearchChannel
from ragent.core.retrieve.channels.vector_global import VectorGlobalSearchChannel
from ragent.core.retrieve.channels.keyword_bm25 import KeywordBM25SearchChannel, BM25Index


def _make_context(**kwargs) -> SearchContext:
    defaults = {"query": "测试查询"}
    defaults.update(kwargs)
    return SearchContext(**defaults)


class TestIntentDirectedSearchChannel:

    @pytest.fixture
    def mock_embedding(self):
        service = AsyncMock()
        service.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
        return service

    @pytest.fixture
    def mock_vector_store(self):
        store = AsyncMock()
        store.search = AsyncMock(return_value=[
            {"id": "1", "content": "意图相关内容", "score": 0.95, "metadata": {}},
        ])
        return store

    def test_enabled_when_high_confidence(self, mock_embedding, mock_vector_store):
        channel = IntentDirectedSearchChannel(mock_embedding, mock_vector_store)
        ctx = _make_context(intent="技术问题", intent_confidence=0.8)
        assert channel.is_enabled(ctx) is True

    def test_disabled_when_low_confidence(self, mock_embedding, mock_vector_store):
        channel = IntentDirectedSearchChannel(mock_embedding, mock_vector_store)
        ctx = _make_context(intent="技术问题", intent_confidence=0.3)
        assert channel.is_enabled(ctx) is False

    def test_disabled_when_no_intent(self, mock_embedding, mock_vector_store):
        channel = IntentDirectedSearchChannel(mock_embedding, mock_vector_store)
        ctx = _make_context(intent="", intent_confidence=0.9)
        assert channel.is_enabled(ctx) is False

    @pytest.mark.asyncio
    async def test_search_returns_chunks(self, mock_embedding, mock_vector_store):
        channel = IntentDirectedSearchChannel(mock_embedding, mock_vector_store)
        ctx = _make_context(intent="技术问题", intent_confidence=0.8)
        result = await channel.search(ctx)
        assert result.channel_name == "intent_directed"
        assert len(result.chunks) == 1
        assert result.chunks[0].content == "意图相关内容"
        assert result.chunks[0].source == "intent_directed"

    @pytest.mark.asyncio
    async def test_search_with_filter(self, mock_embedding, mock_vector_store):
        channel = IntentDirectedSearchChannel(mock_embedding, mock_vector_store)
        ctx = _make_context(intent="技术问题", intent_confidence=0.8)
        await channel.search(ctx)
        mock_vector_store.search.assert_called_once()
        call_kwargs = mock_vector_store.search.call_args
        assert "intent" in call_kwargs.kwargs.get("filter_expr", "")

    @pytest.mark.asyncio
    async def test_search_error_handling(self, mock_embedding, mock_vector_store):
        mock_vector_store.search = AsyncMock(side_effect=RuntimeError("连接失败"))
        channel = IntentDirectedSearchChannel(mock_embedding, mock_vector_store)
        ctx = _make_context(intent="技术问题", intent_confidence=0.8)
        result = await channel.search(ctx)
        assert result.error is not None
        assert len(result.chunks) == 0


class TestVectorGlobalSearchChannel:

    @pytest.fixture
    def mock_embedding(self):
        service = AsyncMock()
        service.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
        return service

    @pytest.fixture
    def mock_vector_store(self):
        store = AsyncMock()
        store.search = AsyncMock(return_value=[
            {"id": "1", "content": "全局内容A", "score": 0.88, "metadata": {}},
            {"id": "2", "content": "全局内容B", "score": 0.75, "metadata": {}},
        ])
        return store

    def test_always_enabled(self, mock_embedding, mock_vector_store):
        channel = VectorGlobalSearchChannel(mock_embedding, mock_vector_store)
        ctx = _make_context()
        assert channel.is_enabled(ctx) is True

    @pytest.mark.asyncio
    async def test_search_returns_chunks(self, mock_embedding, mock_vector_store):
        channel = VectorGlobalSearchChannel(mock_embedding, mock_vector_store)
        ctx = _make_context()
        result = await channel.search(ctx)
        assert result.channel_name == "vector_global"
        assert len(result.chunks) == 2
        assert result.chunks[0].source == "vector_global"

    @pytest.mark.asyncio
    async def test_search_uses_effective_query(self, mock_embedding, mock_vector_store):
        channel = VectorGlobalSearchChannel(mock_embedding, mock_vector_store)
        ctx = _make_context(rewritten_query="重写后的查询")
        await channel.search(ctx)
        mock_embedding.embed_text.assert_called_once_with(["重写后的查询"])


class TestKeywordBM25SearchChannel:

    @pytest.fixture
    def index_with_docs(self):
        index = BM25Index()
        chunks = [
            RetrievedChunk(id="1", content="Python is a programming language", score=0.0),
            RetrievedChunk(id="2", content="Java is also a programming language", score=0.0),
            RetrievedChunk(id="3", content="Machine learning uses Python extensively", score=0.0),
        ]
        index.add_documents(chunks)
        return index

    def test_always_enabled(self):
        channel = KeywordBM25SearchChannel()
        ctx = _make_context()
        assert channel.is_enabled(ctx) is True

    @pytest.mark.asyncio
    async def test_search_returns_results(self, index_with_docs):
        channel = KeywordBM25SearchChannel(index=index_with_docs)
        ctx = _make_context(query="Python programming")
        result = await channel.search(ctx)
        assert result.channel_name == "keyword_bm25"
        assert len(result.chunks) > 0
        assert result.chunks[0].source == "keyword_bm25"

    @pytest.mark.asyncio
    async def test_search_ranks_relevant_higher(self, index_with_docs):
        channel = KeywordBM25SearchChannel(index=index_with_docs)
        ctx = _make_context(query="Python programming")
        result = await channel.search(ctx)
        python_chunks = [c for c in result.chunks if "Python" in c.content]
        assert len(python_chunks) > 0
        assert python_chunks[0].score > 0

    @pytest.mark.asyncio
    async def test_search_empty_index(self):
        channel = KeywordBM25SearchChannel(index=BM25Index())
        ctx = _make_context(query="Python")
        result = await channel.search(ctx)
        assert len(result.chunks) == 0


class TestBM25Index:

    def test_add_and_search(self):
        index = BM25Index()
        chunks = [
            RetrievedChunk(id="1", content="the quick brown fox", score=0.0),
            RetrievedChunk(id="2", content="the lazy dog", score=0.0),
        ]
        index.add_documents(chunks)
        results = index.search("quick fox", top_k=5)
        assert len(results) > 0
        assert results[0][0].id == "1"

    def test_empty_search(self):
        index = BM25Index()
        results = index.search("test", top_k=5)
        assert results == []

    def test_no_matching_docs(self):
        index = BM25Index()
        chunks = [RetrievedChunk(id="1", content="hello world", score=0.0)]
        index.add_documents(chunks)
        results = index.search("xyz", top_k=5)
        assert results == []
