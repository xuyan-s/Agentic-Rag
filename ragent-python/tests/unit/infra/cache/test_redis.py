"""
Redis 缓存服务单元测试

测试 Redis 缓存的读写、JSON 序列化和 TTL 设置。
"""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from ragent.infra.cache.redis import RedisCacheService


class TestRedisCacheService:

    @pytest.fixture
    def cache(self):
        return RedisCacheService(url="redis://localhost:6379/0", prefix="test")

    @pytest.fixture
    def mock_client(self, cache):
        client = AsyncMock()
        cache._client = client
        return client

    def test_init(self, cache):
        assert cache.prefix == "test"
        assert cache.url == "redis://localhost:6379/0"

    def test_make_key(self, cache):
        assert cache._make_key("session:123") == "test:session:123"

    @pytest.mark.asyncio
    async def test_get(self, cache, mock_client):
        mock_client.get = AsyncMock(return_value="cached_value")
        result = await cache.get("mykey")
        mock_client.get.assert_called_once_with("test:mykey")
        assert result == "cached_value"

    @pytest.mark.asyncio
    async def test_get_miss(self, cache, mock_client):
        mock_client.get = AsyncMock(return_value=None)
        result = await cache.get("missing")
        assert result is None

    @pytest.mark.asyncio
    async def test_set(self, cache, mock_client):
        await cache.set("mykey", "myvalue", ttl=300)
        mock_client.set.assert_called_once_with("test:mykey", "myvalue", ex=300)

    @pytest.mark.asyncio
    async def test_delete(self, cache, mock_client):
        await cache.delete("mykey")
        mock_client.delete.assert_called_once_with("test:mykey")

    @pytest.mark.asyncio
    async def test_get_json(self, cache, mock_client):
        mock_client.get = AsyncMock(return_value='{"name": "test", "value": 42}')
        result = await cache.get_json("mykey")
        assert result == {"name": "test", "value": 42}

    @pytest.mark.asyncio
    async def test_get_json_miss(self, cache, mock_client):
        mock_client.get = AsyncMock(return_value=None)
        result = await cache.get_json("missing")
        assert result is None

    @pytest.mark.asyncio
    async def test_set_json(self, cache, mock_client):
        data = {"name": "test", "items": [1, 2, 3]}
        await cache.set_json("mykey", data, ttl=600)
        call_args = mock_client.set.call_args
        assert call_args[0][0] == "test:mykey"
        assert json.loads(call_args[0][1]) == data
        assert call_args[1]["ex"] == 600

    @pytest.mark.asyncio
    async def test_exists(self, cache, mock_client):
        mock_client.exists = AsyncMock(return_value=1)
        result = await cache.exists("mykey")
        assert result is True

    @pytest.mark.asyncio
    async def test_exists_not(self, cache, mock_client):
        mock_client.exists = AsyncMock(return_value=0)
        result = await cache.exists("missing")
        assert result is False

    @pytest.mark.asyncio
    async def test_mget(self, cache, mock_client):
        mock_client.mget = AsyncMock(return_value=["val1", "val2", None])
        result = await cache.mget(["key1", "key2", "key3"])
        assert len(result) == 3
        assert result[0] == "val1"
        assert result[2] is None

    @pytest.mark.asyncio
    async def test_mget_empty(self, cache, mock_client):
        result = await cache.mget([])
        assert result == []

    @pytest.mark.asyncio
    async def test_close(self, cache, mock_client):
        await cache.close()
        mock_client.close.assert_called_once()
        assert cache._client is None
