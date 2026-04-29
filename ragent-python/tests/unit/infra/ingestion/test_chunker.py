"""
文本分块器单元测试

测试不同分块策略的功能。
"""

import pytest

from ragent.infra.ingestion.chunker import TextChunker, TextChunk, get_chunker


class TestTextChunker:
    """文本分块器测试"""

    @pytest.fixture
    def sample_text(self):
        return """这是第一段内容。它包含多个句子。这是第二个句子。

这是第二段内容。它也有多个句子。这是第二个句子。

这是第三段内容。它同样有多个句子。这是第二个句子。"""

    def test_chunk_by_paragraph(self, sample_text):
        """测试按段落分块"""
        chunker = TextChunker(strategy="paragraph", chunk_size=500, chunk_overlap=0)
        chunks = chunker.chunk(sample_text)

        assert len(chunks) > 0
        assert all(isinstance(chunk, TextChunk) for chunk in chunks)
        assert chunks[0].chunk_index == 0
        assert chunks[0].metadata["chunk_index"] == 0

    def test_chunk_by_sentence(self):
        """测试按句子分块"""
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        chunker = TextChunker(strategy="sentence", chunk_size=20, chunk_overlap=0)
        chunks = chunker.chunk(text)

        assert len(chunks) > 1
        assert all(isinstance(chunk, TextChunk) for chunk in chunks)

    def test_chunk_by_fixed_size(self, sample_text):
        """测试按固定大小分块"""
        chunker = TextChunker(strategy="fixed", chunk_size=50, chunk_overlap=10)
        chunks = chunker.chunk(sample_text)

        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.content) <= 50

    def test_chunk_empty_text(self):
        """测试空文本"""
        chunker = TextChunker(strategy="paragraph")
        chunks = chunker.chunk("")

        assert len(chunks) == 0

    def test_chunk_metadata(self, sample_text):
        """测试分块元数据"""
        chunker = TextChunker(strategy="paragraph", chunk_size=500)
        metadata = {"source": "test", "doc_id": "123"}
        chunks = chunker.chunk(sample_text, metadata=metadata)

        for chunk in chunks:
            assert chunk.metadata["source"] == "test"
            assert chunk.metadata["doc_id"] == "123"
            assert "chunk_index" in chunk.metadata
            assert "total_chunks" in chunk.metadata

    def test_chunk_overlap(self):
        """测试分块重叠"""
        text = "A" * 100
        chunker = TextChunker(strategy="fixed", chunk_size=50, chunk_overlap=20)
        chunks = chunker.chunk(text)

        assert len(chunks) > 1

    def test_unknown_strategy(self):
        """测试未知策略"""
        chunker = TextChunker(strategy="unknown")

        with pytest.raises(ValueError, match="Unknown strategy"):
            chunker.chunk("some text")

    def test_get_chunker_singleton(self):
        """测试全局分块器单例"""
        chunker1 = get_chunker()
        chunker2 = get_chunker()

        assert chunker1 is chunker2

    def test_get_chunker_with_params(self):
        """测试带参数的全局分块器"""
        from ragent.infra.ingestion import chunker as chunker_module
        chunker_module._chunker = None
        
        chunker = get_chunker(strategy="sentence", chunk_size=100, chunk_overlap=20)

        assert chunker.strategy == "sentence"
        assert chunker.chunk_size == 100
        assert chunker.chunk_overlap == 20
