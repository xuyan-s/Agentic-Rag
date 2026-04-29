"""
Rerank 重排序后处理器

调用 Rerank 服务对检索结果进行 cross-encoder 重排序，
提升最终结果的相关性。
"""

import logging

from ragent.core.retrieve.base import (
    SearchResultPostProcessor,
    SearchContext,
    RetrievedChunk,
)
from ragent.infra.rerank.base import RerankService

logger = logging.getLogger(__name__)


class RerankPostProcessor:
    """
    Rerank 重排序后处理器
    
    使用 cross-encoder 模型对检索结果重新排序，
    比向量相似度更精准地衡量查询与文档的相关性。
    """
    
    name = "rerank"
    order = 2
    
    def __init__(self, rerank_service: RerankService, top_n: int | None = None):
        self.rerank_service = rerank_service
        self.top_n = top_n
    
    async def process(
        self, results: list[RetrievedChunk], context: SearchContext
    ) -> list[RetrievedChunk]:
        if not results:
            return results
        
        documents = [
            {"id": chunk.id, "content": chunk.content, "metadata": chunk.metadata}
            for chunk in results
        ]
        
        try:
            reranked_docs = await self.rerank_service.rerank(
                query=context.effective_query,
                documents=documents,
            )
        except Exception as e:
            logger.error("rerank_error: %s", e)
            return results
        
        reranked_chunks = []
        for doc in reranked_docs:
            chunk = RetrievedChunk(
                id=doc.get("id", ""),
                content=doc.get("content", ""),
                score=doc.get("relevance_score", 0.0),
                metadata=doc.get("metadata", {}),
                source="rerank",
            )
            reranked_chunks.append(chunk)
        
        if self.top_n:
            reranked_chunks = reranked_chunks[:self.top_n]
        
        logger.info("rerank_complete: input=%d output=%d", len(results), len(reranked_chunks))
        
        return reranked_chunks
