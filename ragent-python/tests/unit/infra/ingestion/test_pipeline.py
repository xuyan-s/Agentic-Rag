"""
入库流水线单元测试

测试完整的入库流程：解析 → 分块 → 向量化 → 存储。
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from ragent.infra.ingestion.pipeline import IngestionPipeline, get_ingestion_pipeline
from ragent.infra.ingestion.parser import ParsedDocument
from ragent.infra.ingestion.chunker import TextChunk


class TestIngestionPipeline:
    """入库流水线测试"""

    @pytest.fixture
    def mock_embedding_service(self):
        service = AsyncMock()
        service.embed_text = AsyncMock(return_value=[[0.1, 0.2], [0.3, 0.4]])
        return service

    @pytest.fixture
    def mock_vector_store(self):
        store = AsyncMock()
        store.upsert = AsyncMock()
        return store

    @pytest.fixture
    def pipeline(self, mock_embedding_service, mock_vector_store):
        return IngestionPipeline(
            embedding_service=mock_embedding_service,
            vector_store=mock_vector_store,
        )

    @pytest.mark.asyncio
    async def test_ingest_content(self, pipeline):
        """测试文本内容入库"""
        content = "这是测试内容。用于验证入库流程。"
        metadata = {"source": "test"}

        result = await pipeline.ingest_content(content, metadata)

        assert result["status"] == "success"
        assert result["chunks_stored"] > 0

    @pytest.mark.asyncio
    async def test_ingest_file(self, pipeline, tmp_path):
        """测试文件入库"""
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("这是测试文件内容。\n用于验证文件入库流程。", encoding="utf-8")

        result = await pipeline.ingest_file(txt_file)

        assert result["status"] == "success"
        assert result["chunks_stored"] > 0

    @pytest.mark.asyncio
    async def test_ingest_without_storage(self, tmp_path):
        """测试没有存储服务时的入库"""
        pipeline = IngestionPipeline(
            embedding_service=None,
            vector_store=None,
        )

        txt_file = tmp_path / "test.txt"
        txt_file.write_text("测试内容", encoding="utf-8")

        result = await pipeline.ingest_file(txt_file)

        assert result["status"] == "no_storage"

    @pytest.mark.asyncio
    async def test_ingest_empty_content(self, pipeline):
        """测试空内容入库"""
        result = await pipeline.ingest_content("")

        assert result["status"] == "empty"
        assert result["chunks_stored"] == 0

    @pytest.mark.asyncio
    async def test_store_chunks(self, pipeline, mock_embedding_service, mock_vector_store):
        """测试分块存储"""
        chunks = [
            TextChunk(content="块1", chunk_index=0, metadata={}),
            TextChunk(content="块2", chunk_index=1, metadata={}),
        ]

        result = await pipeline._store_chunks(chunks, {"source": "test"})

        assert result["status"] == "success"
        assert result["chunks_stored"] == 2
        mock_embedding_service.embed_text.assert_called_once()
        mock_vector_store.upsert.assert_called_once()

    def test_get_ingestion_pipeline_singleton(self, mock_embedding_service, mock_vector_store):
        """测试全局流水线单例"""
        pipeline1 = get_ingestion_pipeline(mock_embedding_service, mock_vector_store)
        pipeline2 = get_ingestion_pipeline(mock_embedding_service, mock_vector_store)

        assert pipeline1 is pipeline2
