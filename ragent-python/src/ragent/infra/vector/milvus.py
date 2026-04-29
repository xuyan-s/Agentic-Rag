"""
Milvus 向量数据库实现

基于 pymilvus 的异步封装，支持向量写入、检索和删除。
"""

import logging
from typing import Optional

from ragent.config.settings import settings
from ragent.infra.vector.base import VectorStore

logger = logging.getLogger(__name__)


class MilvusVectorStore(VectorStore):
    """
    Milvus 向量数据库实现
    
    支持自动建表、向量写入、相似度检索和删除。
    """
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 19530,
        collection_name: str = "ragent_chunks",
        dimension: int = 1024,
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.dimension = dimension
        self._client = None
        self._collection = None
    
    def _get_client(self):
        """获取 Milvus 连接"""
        if self._client is None:
            try:
                from pymilvus import MilvusClient
                self._client = MilvusClient(
                    uri=f"http://{self.host}:{self.port}"
                )
            except ImportError:
                raise ImportError("pymilvus is required. Install with: pip install pymilvus")
        return self._client
    
    def _ensure_collection(self):
        """确保集合存在，且索引已创建"""
        client = self._get_client()
        if not client.has_collection(self.collection_name):
            from pymilvus import CollectionSchema, FieldSchema, DataType

            fields = [
                FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
                FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
                FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="metadata", dtype=DataType.JSON),
            ]
            schema = CollectionSchema(fields=fields, enable_dynamic_field=True)
            client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
            )
            logger.info("milvus_collection_created: collection=%s", self.collection_name)

        # 检查索引是否存在，不存在则创建
        index_info = client.describe_index(self.collection_name, "vector")
        if not index_info:
            from pymilvus import IndexParams

            index_params = IndexParams()
            index_params.add_index(
                field_name="vector",
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 1024},
            )
            client.create_index(
                collection_name=self.collection_name,
                index_params=index_params,
            )
            logger.info("milvus_index_created: collection=%s", self.collection_name)
    
    async def upsert(self, vectors: list[list[float]], metadata: list[dict]):
        """
        写入向量数据
        
        Args:
            vectors: 向量列表
            metadata: 元数据列表，每条必须包含 id、content 字段
        """
        if not vectors or not metadata:
            return
        
        self._ensure_collection()
        client = self._get_client()
        
        data = []
        for vec, meta in zip(vectors, metadata):
            row = {
                "id": meta.get("id", ""),
                "vector": vec,
                "content": meta.get("content", ""),
                "metadata": meta,
            }
            data.append(row)
        
        client.insert(
            collection_name=self.collection_name,
            data=data,
        )
        logger.info("milvus_upsert: count=%d collection=%s", len(data), self.collection_name)
    
    async def search(self, vector: list[float], top_k: int = 10, **kwargs) -> list[dict]:
        """
        向量相似度检索
        
        Args:
            vector: 查询向量
            top_k: 返回最相似的 K 条结果
            **kwargs: 额外过滤条件，如 filter_expr
            
        Returns:
            检索结果列表，每条包含 id、content、metadata、score
        """
        self._ensure_collection()
        client = self._get_client()
        
        filter_expr = kwargs.get("filter_expr", "")
        
        results = client.search(
            collection_name=self.collection_name,
            data=[vector],
            limit=top_k,
            output_fields=["id", "content", "metadata"],
            filter=filter_expr if filter_expr else "",
        )
        
        hits = []
        if results and len(results) > 0:
            for hit in results[0]:
                entity = hit.get("entity", {})
                hits.append({
                    "id": entity.get("id", hit.get("id", "")),
                    "content": entity.get("content", ""),
                    "metadata": entity.get("metadata", {}),
                    "score": hit.get("distance", 0.0),
                })
        
        logger.info("milvus_search: top_k=%d hits=%d", top_k, len(hits))
        return hits
    
    async def delete(self, ids: list[str]):
        """
        删除向量数据
        
        Args:
            ids: 要删除的文档 ID 列表
        """
        if not ids:
            return
        
        client = self._get_client()
        client.delete(
            collection_name=self.collection_name,
            filter=f'id in {ids}',
        )
        logger.info("milvus_delete: count=%d collection=%s", len(ids), self.collection_name)


_vector_store: Optional[MilvusVectorStore] = None


def get_vector_store() -> MilvusVectorStore:
    """获取全局向量库实例"""
    global _vector_store
    if _vector_store is None:
        _vector_store = MilvusVectorStore(
            host=settings.milvus_host,
            port=settings.milvus_port,
            collection_name=settings.milvus_collection_name,
            dimension=settings.embedding_dimension,
        )
    return _vector_store


def set_vector_store(store: VectorStore):
    """设置向量库实例"""
    global _vector_store
    _vector_store = store
