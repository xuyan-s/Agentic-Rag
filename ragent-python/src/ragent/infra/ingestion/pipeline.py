"""
入库流水线

整合文档解析、分块、向量化和存储的完整流水线。
"""

import uuid
import logging
from pathlib import Path
from typing import Optional

from ragent.infra.ingestion.parser import DocumentParser, get_parser, ParsedDocument
from ragent.infra.ingestion.chunker import TextChunker, get_chunker, TextChunk
from ragent.infra.embedding.base import EmbeddingService
from ragent.infra.vector.base import VectorStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    文档入库流水线
    
    流程：文档 → 解析 → 分块 → 向量化 → 存储
    """
    
    def __init__(
        self,
        parser: Optional[DocumentParser] = None,
        chunker: Optional[TextChunker] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStore] = None,
    ):
        """
        初始化入库流水线
        
        Args:
            parser: 文档解析器
            chunker: 文本分块器
            embedding_service: Embedding 服务
            vector_store: 向量存储
        """
        self.parser = parser or get_parser()
        self.chunker = chunker or get_chunker()
        self.embedding_service = embedding_service
        self.vector_store = vector_store
    
    async def ingest_file(self, file_path: str | Path, metadata: Optional[dict] = None) -> dict:
        """
        入库单个文件
        
        Args:
            file_path: 文件路径
            metadata: 额外元数据
            
        Returns:
            入库结果统计
        """
        logger.info("ingestion_start", file_path=str(file_path))
        
        doc = await self.parser.parse(file_path, metadata)
        chunks = self.chunker.chunk(doc.content, doc.metadata)
        
        result = await self._store_chunks(chunks, doc.metadata)
        
        logger.info("ingestion_complete", file_path=str(file_path), chunks=result["chunks_stored"])
        return result
    
    async def ingest_content(self, content: str, metadata: Optional[dict] = None) -> dict:
        """
        入库纯文本内容
        
        Args:
            content: 文本内容
            metadata: 额外元数据
            
        Returns:
            入库结果统计
        """
        logger.info("ingestion_content_start", content_length=len(content))
        
        chunks = self.chunker.chunk(content, metadata or {})
        
        result = await self._store_chunks(chunks, metadata or {})
        
        logger.info("ingestion_content_complete", chunks=result["chunks_stored"])
        return result
    
    async def _store_chunks(self, chunks: list[TextChunk], metadata: dict) -> dict:
        """
        存储分块结果
        
        Args:
            chunks: 文本块列表
            metadata: 元数据
            
        Returns:
            入库结果统计
        """
        if not chunks:
            return {"chunks_stored": 0, "status": "empty"}
        
        if self.embedding_service and self.vector_store:
            texts = [chunk.content for chunk in chunks]
            vectors = await self.embedding_service.embed_text(texts)
            
            chunk_metadata = []
            for chunk in chunks:
                chunk_id = str(uuid.uuid4())
                meta = {
                    "chunk_id": chunk_id,
                    "content": chunk.content,
                    **chunk.metadata,
                    **metadata,
                }
                chunk_metadata.append(meta)
            
            await self.vector_store.upsert(vectors, chunk_metadata)
            
            return {
                "chunks_stored": len(chunks),
                "status": "success",
            }
        else:
            return {
                "chunks_stored": len(chunks),
                "status": "no_storage",
                "message": "Embedding service or vector store not configured",
            }


_pipeline: Optional[IngestionPipeline] = None


def get_ingestion_pipeline(
    embedding_service: Optional[EmbeddingService] = None,
    vector_store: Optional[VectorStore] = None,
) -> IngestionPipeline:
    """获取全局入库流水线实例"""
    global _pipeline
    if _pipeline is None:
        _pipeline = IngestionPipeline(
            embedding_service=embedding_service,
            vector_store=vector_store,
        )
    return _pipeline
