"""
Milvus 向量库单元测试

测试 Milvus 向量库的写入、检索和删除操作。
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from ragent.infra.vector.milvus import MilvusVectorStore


class TestMilvusVectorStore:

    @pytest.fixture
    def store(self):
        return MilvusVectorStore(
            host="localhost",
            port=19530,
            collection_name="test_collection",
            dimension=128,
        )

    def test_init(self, store):
        assert store.host == "localhost"
        assert store.port == 19530
        assert store.collection_name == "test_collection"
        assert store.dimension == 128

    @pytest.mark.asyncio
    async def test_upsert(self, store):
        mock_client = MagicMock()
        mock_client.has_collection.return_value = True
        mock_client.insert = MagicMock()
        
        store._client = mock_client
        
        vectors = [[0.1] * 128, [0.2] * 128]
        metadata = [
            {"id": "doc1", "content": "内容A"},
            {"id": "doc2", "content": "内容B"},
        ]
        
        await store.upsert(vectors, metadata)
        mock_client.insert.assert_called_once()
        call_args = mock_client.insert.call_args
        assert call_args.kwargs["collection_name"] == "test_collection"
        assert len(call_args.kwargs["data"]) == 2

    @pytest.mark.asyncio
    async def test_search(self, store):
        mock_client = MagicMock()
        mock_client.has_collection.return_value = True
        mock_client.search.return_value = [[
            {"id": "hit1", "entity": {"id": "doc1", "content": "内容A", "metadata": {}}, "distance": 0.95},
            {"id": "hit2", "entity": {"id": "doc2", "content": "内容B", "metadata": {}}, "distance": 0.85},
        ]]
        
        store._client = mock_client
        
        results = await store.search([0.1] * 128, top_k=5)
        assert len(results) == 2
        assert results[0]["score"] == 0.95
        assert results[0]["content"] == "内容A"

    @pytest.mark.asyncio
    async def test_search_with_filter(self, store):
        mock_client = MagicMock()
        mock_client.has_collection.return_value = True
        mock_client.search.return_value = [[]]
        
        store._client = mock_client
        
        await store.search([0.1] * 128, top_k=5, filter_expr='intent == "技术"')
        call_kwargs = mock_client.search.call_args.kwargs
        assert call_kwargs["filter"] == 'intent == "技术"'

    @pytest.mark.asyncio
    async def test_delete(self, store):
        mock_client = MagicMock()
        mock_client.has_collection.return_value = True
        mock_client.delete = MagicMock()
        
        store._client = mock_client
        
        await store.delete(["doc1", "doc2"])
        mock_client.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_upsert_empty(self, store):
        await store.upsert([], [])
        assert store._client is None

    @pytest.mark.asyncio
    async def test_delete_empty(self, store):
        await store.delete([])
        assert store._client is None
