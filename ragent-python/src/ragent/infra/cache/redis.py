"""
Redis 缓存服务实现

支持 Session 缓存、LLM 响应缓存、意图树缓存等多层缓存。
"""

import json
import logging
from typing import Any, Optional

from ragent.config.settings import settings
from ragent.infra.cache.base import CacheService

logger = logging.getLogger(__name__)


class RedisCacheService(CacheService):
    """
    Redis 缓存服务
    
    支持字符串、JSON 对象的缓存，带 TTL 过期。
    """
    
    def __init__(self, url: str = "redis://localhost:6379/0", prefix: str = "ragent"):
        self.url = url
        self.prefix = prefix
        self._client = None
    
    def _get_client(self):
        """获取 Redis 连接"""
        if self._client is None:
            try:
                import redis.asyncio as aioredis
                self._client = aioredis.from_url(
                    self.url,
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5,
                )
            except ImportError:
                raise ImportError("redis is required. Install with: pip install redis")
        return self._client
    
    def _make_key(self, key: str) -> str:
        """构建带前缀的缓存键"""
        return f"{self.prefix}:{key}"
    
    async def get(self, key: str) -> str | None:
        """
        获取缓存值
        
        Args:
            key: 缓存键
            
        Returns:
            缓存值，不存在返回 None
        """
        client = self._get_client()
        full_key = self._make_key(key)
        value = await client.get(full_key)
        if value is not None:
            logger.debug("cache_hit: key=%s", key)
        else:
            logger.debug("cache_miss: key=%s", key)
        return value
    
    async def set(self, key: str, value: str, ttl: int | None = None):
        """
        设置缓存值
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒），None 表示使用默认 TTL
        """
        client = self._get_client()
        full_key = self._make_key(key)
        effective_ttl = ttl or settings.redis_cache_ttl
        await client.set(full_key, value, ex=effective_ttl)
        logger.debug("cache_set: key=%s ttl=%d", key, effective_ttl)
    
    async def delete(self, key: str):
        """
        删除缓存
        
        Args:
            key: 缓存键
        """
        client = self._get_client()
        full_key = self._make_key(key)
        await client.delete(full_key)
        logger.debug("cache_delete: key=%s", key)
    
    async def get_json(self, key: str) -> Any | None:
        """
        获取 JSON 缓存值并反序列化
        
        Args:
            key: 缓存键
            
        Returns:
            反序列化后的对象，不存在返回 None
        """
        value = await self.get(key)
        if value is None:
            return None
        return json.loads(value)
    
    async def set_json(self, key: str, value: Any, ttl: int | None = None):
        """
        序列化为 JSON 并设置缓存
        
        Args:
            key: 缓存键
            value: 可序列化的对象
            ttl: 过期时间（秒）
        """
        await self.set(key, json.dumps(value, ensure_ascii=False), ttl)
    
    async def exists(self, key: str) -> bool:
        """
        检查缓存键是否存在
        
        Args:
            key: 缓存键
            
        Returns:
            是否存在
        """
        client = self._get_client()
        full_key = self._make_key(key)
        return bool(await client.exists(full_key))
    
    async def mget(self, keys: list[str]) -> list[str | None]:
        """
        批量获取缓存值

        Args:
            keys: 缓存键列表

        Returns:
            值列表，与输入顺序对应
        """
        if not keys:
            return []
        client = self._get_client()
        full_keys = [self._make_key(k) for k in keys]
        return await client.mget(full_keys)
    
    async def close(self):
        """关闭 Redis 连接"""
        if self._client:
            await self._client.close()
            self._client = None


_cache_service: Optional[RedisCacheService] = None


def get_cache_service() -> RedisCacheService:
    """获取全局缓存服务实例"""
    global _cache_service
    if _cache_service is None:
        _cache_service = RedisCacheService(url=settings.redis_url)
    return _cache_service


def set_cache_service(service: CacheService):
    """设置缓存服务实例"""
    global _cache_service
    _cache_service = service
