"""
全局向量检索通道

在全量向量空间中进行相似度检索，作为意图定向检索的兜底。
当意图置信度不足时启用，保证检索召回率。
"""

import logging
import time

from ragent.core.retrieve.base import (
    SearchChannel,
    SearchContext,
    SearchChannelResult,
    RetrievedChunk,
)
from ragent.infra.vector.base import VectorStore
from ragent.infra.embedding.base import EmbeddingService

logger = logging.getLogger(__name__)


class VectorGlobalSearchChannel:
    """
    全局向量检索通道
    
    在全量向量空间中检索，不限定意图分区。
    作为意图定向检索的兜底，保证召回率。
    """
    
    name = "vector_global"
    
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
    
    def is_enabled(self, context: SearchContext) -> bool:
        return True
    
    async def search(self, context: SearchContext) -> SearchChannelResult:
        start = time.perf_counter()
        
        try:
            query_vectors = await self.embedding_service.embed_text(
                [context.effective_query]
            )
            query_vector = query_vectors[0]
            
            raw_results = await self.vector_store.search(
                vector=query_vector,
                top_k=context.top_k,
            )
            
            chunks = []
            for item in raw_results:
                chunks.append(RetrievedChunk(
                    id=item.get("id", ""),
                    content=item.get("content", ""),
                    score=item.get("score", 0.0),
                    metadata=item.get("metadata", {}),
                    source=self.name,
                ))
            
            elapsed = (time.perf_counter() - start) * 1000
            logger.info("vector_global_search: hits=%d elapsed=%.2fms", len(chunks), elapsed)
            
            return SearchChannelResult(
                channel_name=self.name,
                chunks=chunks,
                elapsed_ms=elapsed,
            )
        
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error("vector_global_search_error: %s elapsed=%.2fms", e, elapsed)
            return SearchChannelResult(
                channel_name=self.name,
                elapsed_ms=elapsed,
                error=str(e),
            )
