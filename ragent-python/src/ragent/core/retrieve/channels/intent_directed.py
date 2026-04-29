"""
意图定向检索通道

根据意图识别结果，在对应的知识库分区中进行定向检索。
当意图置信度足够高时启用，检索范围更精准。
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


class IntentDirectedSearchChannel:
    """
    意图定向检索通道

    当意图置信度 >= 阈值时启用，在意图对应的知识库分区中检索。
    检索范围更小、更精准。

    注意：
    - intent 字段通过 metadata.intent 存储在 Milvus 中
    - filter_expr 使用 metadata["intent"] 语法过滤
    - 如果 intent 不在允许列表中，则退化为全局检索（不加 filter）
    """

    name = "intent_directed"

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        confidence_threshold: float = 0.6,
        allowed_intents: list[str] | None = None,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.confidence_threshold = confidence_threshold
        self.allowed_intents = set(allowed_intents) if allowed_intents else None
    
    def is_enabled(self, context: SearchContext) -> bool:
        return bool(context.intent) and context.intent_confidence >= self.confidence_threshold
    
    async def search(self, context: SearchContext) -> SearchChannelResult:
        start = time.perf_counter()
        
        try:
            query_vectors = await self.embedding_service.embed_text(
                [context.effective_query]
            )
            query_vector = query_vectors[0]
            
            filter_expr = ""
            if context.intent:
                intent = context.intent.strip()
                # 白名单校验：防止 Milvus filter 表达式注入
                if self.allowed_intents is None or intent in self.allowed_intents:
                    # Milvus JSON 字段过滤语法：metadata["intent"] == "xxx"
                    filter_expr = f'metadata["intent"] == "{intent}"'
                else:
                    logger.warning(
                        "intent_not_allowed: intent=%s allowed=%s",
                        intent, self.allowed_intents,
                    )
            
            raw_results = await self.vector_store.search(
                vector=query_vector,
                top_k=context.top_k,
                filter_expr=filter_expr,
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
            logger.info(
                "intent_directed_search: intent=%s confidence=%.2f hits=%d elapsed=%.2fms",
                context.intent, context.intent_confidence, len(chunks), elapsed,
            )
            
            return SearchChannelResult(
                channel_name=self.name,
                chunks=chunks,
                elapsed_ms=elapsed,
            )
        
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error("intent_directed_search_error: %s elapsed=%.2fms", e, elapsed)
            return SearchChannelResult(
                channel_name=self.name,
                elapsed_ms=elapsed,
                error=str(e),
            )
