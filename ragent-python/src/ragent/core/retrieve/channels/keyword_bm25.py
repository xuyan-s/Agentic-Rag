"""
BM25 关键词检索通道

基于 BM25 算法的关键词检索，补充向量检索的语义盲区。
当查询中包含专有名词、编号等精确匹配场景时效果显著。
"""

import logging
import math
import time
from collections import Counter
from typing import Optional

import jieba

from ragent.core.retrieve.base import (
    SearchChannel,
    SearchContext,
    SearchChannelResult,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)


class BM25Index:
    """
    内存 BM25 索引

    适用于中小规模文档集的快速关键词检索。
    生产环境应替换为 Elasticsearch 等外部索引。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_count = 0
        self.avg_doc_len = 0.0
        self.doc_tokens: list[list[str]] = []
        self.doc_chunks: list[RetrievedChunk] = []
        self.df: Counter = Counter()

    def _tokenize(self, text: str) -> list[str]:
        return [t for t in jieba.cut(text.lower()) if t.strip()]

    def add_documents(self, chunks: list[RetrievedChunk]):
        for chunk in chunks:
            tokens = self._tokenize(chunk.content)
            self.doc_tokens.append(tokens)
            self.doc_chunks.append(chunk)
            self.df.update(set(tokens))

        self.doc_count = len(self.doc_tokens)
        total_len = sum(len(t) for t in self.doc_tokens)
        self.avg_doc_len = total_len / self.doc_count if self.doc_count > 0 else 0

    def search(self, query: str, top_k: int = 10) -> list[tuple[RetrievedChunk, float]]:
        if self.doc_count == 0:
            return []

        query_tokens = self._tokenize(query)
        scores = []

        for idx, doc_tokens in enumerate(self.doc_tokens):
            score = 0.0
            doc_len = len(doc_tokens)
            tf_map = Counter(doc_tokens)

            for token in query_tokens:
                if token not in tf_map:
                    continue

                tf = tf_map[token]
                df = self.df.get(token, 0)

                idf = math.log(
                    (self.doc_count - df + 0.5) / (df + 0.5) + 1.0
                )

                tf_norm = (
                    tf * (self.k1 + 1)
                    / (tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len))
                )

                score += idf * tf_norm

            if score > 0:
                scores.append((self.doc_chunks[idx], score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class KeywordBM25SearchChannel:
    """
    BM25 关键词检索通道

    基于关键词精确匹配的检索，补充向量检索的语义盲区。
    始终启用，与向量检索形成互补。
    """

    name = "keyword_bm25"

    def __init__(self, index: Optional[BM25Index] = None):
        self.index = index or BM25Index()

    def is_enabled(self, context: SearchContext) -> bool:
        return True

    async def search(self, context: SearchContext) -> SearchChannelResult:
        start = time.perf_counter()

        try:
            results = self.index.search(
                query=context.effective_query,
                top_k=context.top_k,
            )

            chunks = []
            for chunk, score in results:
                chunk_copy = RetrievedChunk(
                    id=chunk.id,
                    content=chunk.content,
                    score=score,
                    metadata=chunk.metadata,
                    source=self.name,
                )
                chunks.append(chunk_copy)

            elapsed = (time.perf_counter() - start) * 1000
            logger.info("keyword_bm25_search: hits=%d elapsed=%.2fms", len(chunks), elapsed)

            return SearchChannelResult(
                channel_name=self.name,
                chunks=chunks,
                elapsed_ms=elapsed,
            )

        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error("keyword_bm25_search_error: %s elapsed=%.2fms", e, elapsed)
            return SearchChannelResult(
                channel_name=self.name,
                elapsed_ms=elapsed,
                error=str(e),
            )
