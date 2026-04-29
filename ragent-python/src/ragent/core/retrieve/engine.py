"""
多路检索引擎

编排多个检索通道并行执行，合并结果后经过后处理链过滤排序。
"""

import asyncio
import logging
from typing import Optional

from ragent.core.retrieve.base import (
    SearchChannel,
    SearchResultPostProcessor,
    SearchContext,
    SearchChannelResult,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)


class MultiChannelRetrievalEngine:
    """
    多路检索引擎
    
    编排多个检索通道并行执行，合并结果后经过后处理链过滤排序。
    支持动态注册通道和后处理器。
    """
    
    def __init__(
        self,
        channels: Optional[list[SearchChannel]] = None,
        postprocessors: Optional[list[SearchResultPostProcessor]] = None,
    ):
        self.channels: list[SearchChannel] = channels or []
        self.postprocessors: list[SearchResultPostProcessor] = postprocessors or []
    
    def register_channel(self, channel: SearchChannel):
        """注册检索通道"""
        self.channels.append(channel)
        logger.info("channel_registered: %s", channel.name)
    
    def register_postprocessor(self, processor: SearchResultPostProcessor):
        """注册后处理器"""
        self.postprocessors.append(processor)
        self.postprocessors.sort(key=lambda p: p.order)
        logger.info("postprocessor_registered: %s (order=%d)", processor.name, processor.order)
    
    async def retrieve(self, context: SearchContext) -> list[RetrievedChunk]:
        """
        执行多路检索
        
        1. 筛选启用的通道
        2. 并行执行所有启用的通道
        3. 合并结果
        4. 执行后处理链
        
        Args:
            context: 检索上下文
            
        Returns:
            检索结果列表
        """
        enabled_channels = [
            ch for ch in self.channels if ch.is_enabled(context)
        ]
        
        if not enabled_channels:
            logger.warning("no_enabled_channels: query=%s", context.query)
            return []
        
        channel_names = [ch.name for ch in enabled_channels]
        logger.info("retrieve_start: query=%s channels=%s", context.query, channel_names)
        
        channel_results = await asyncio.gather(
            *[ch.search(context) for ch in enabled_channels],
            return_exceptions=True,
        )
        
        all_chunks: list[RetrievedChunk] = []
        for result in channel_results:
            if isinstance(result, Exception):
                logger.error("channel_error: %s", result)
                continue
            if isinstance(result, SearchChannelResult):
                if result.error:
                    logger.warning(
                        "channel_failed: %s error=%s",
                        result.channel_name, result.error,
                    )
                all_chunks.extend(result.chunks)
        
        logger.info("retrieve_merged: total_chunks=%d", len(all_chunks))
        
        processed = await self._run_postprocessors(all_chunks, context)
        
        logger.info("retrieve_complete: final_count=%d", len(processed))
        return processed
    
    async def _run_postprocessors(
        self, chunks: list[RetrievedChunk], context: SearchContext
    ) -> list[RetrievedChunk]:
        """执行后处理链"""
        result = chunks
        for processor in self.postprocessors:
            try:
                result = await processor.process(result, context)
                logger.debug(
                    "postprocessor_applied: %s remaining=%d",
                    processor.name, len(result),
                )
            except Exception as e:
                logger.error(
                    "postprocessor_error: %s error=%s",
                    processor.name, e,
                )
        return result


_engine: Optional[MultiChannelRetrievalEngine] = None


def get_retrieval_engine() -> MultiChannelRetrievalEngine:
    """获取全局检索引擎实例"""
    global _engine
    if _engine is None:
        _engine = MultiChannelRetrievalEngine()
    return _engine


def set_retrieval_engine(engine: MultiChannelRetrievalEngine):
    """设置检索引擎实例"""
    global _engine
    _engine = engine
