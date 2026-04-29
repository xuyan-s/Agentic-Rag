"""
文档解析器单元测试

测试 PDF、DOCX、TXT、Markdown 格式的解析功能。
"""

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from ragent.infra.ingestion.parser import DocumentParser, ParsedDocument, get_parser


class TestDocumentParser:
    """文档解析器测试"""

    @pytest.fixture
    def parser(self):
        return DocumentParser()

    @pytest.fixture
    def temp_txt_file(self, tmp_path):
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("这是测试文本内容\n第二行内容\n第三行内容", encoding="utf-8")
        return txt_file

    @pytest.fixture
    def temp_md_file(self, tmp_path):
        md_file = tmp_path / "test.md"
        md_file.write_text("# 标题\n\n这是**粗体**和*斜体*文本\n\n- 列表项1\n- 列表项2\n\n> 引用内容", encoding="utf-8")
        return md_file

    @pytest.mark.asyncio
    async def test_parse_txt_file(self, parser, temp_txt_file):
        """测试 TXT 文件解析"""
        result = await parser.parse(temp_txt_file)

        assert isinstance(result, ParsedDocument)
        assert "这是测试文本内容" in result.content
        assert result.file_type == "text"
        assert result.metadata["file_name"] == "test.txt"

    @pytest.mark.asyncio
    async def test_parse_markdown_file(self, parser, temp_md_file):
        """测试 Markdown 文件解析"""
        result = await parser.parse(temp_md_file)

        assert isinstance(result, ParsedDocument)
        assert "标题" in result.content
        assert "**" not in result.content
        assert "#" not in result.content
        assert result.file_type == "markdown"

    @pytest.mark.asyncio
    async def test_parse_unsupported_file(self, parser, tmp_path):
        """测试不支持的文件格式"""
        unsupported_file = tmp_path / "test.exe"
        unsupported_file.write_bytes(b"fake content")

        with pytest.raises(ValueError, match="Unsupported file type"):
            await parser.parse(unsupported_file)

    @pytest.mark.asyncio
    async def test_parse_nonexistent_file(self, parser):
        """测试不存在的文件"""
        with pytest.raises(FileNotFoundError):
            await parser.parse("/nonexistent/path/file.txt")

    @pytest.mark.asyncio
    async def test_parse_bytes_txt(self, parser):
        """测试字节流 TXT 解析"""
        content = "这是字节流测试内容".encode("utf-8")
        result = await parser.parse_bytes(content, "test.txt")

        assert isinstance(result, ParsedDocument)
        assert "这是字节流测试内容" in result.content
        assert result.metadata["file_size"] == len(content)

    @pytest.mark.asyncio
    async def test_parse_bytes_markdown(self, parser):
        """测试字节流 Markdown 解析"""
        content = "# 标题\n\n**粗体**文本".encode("utf-8")
        result = await parser.parse_bytes(content, "test.md")

        assert isinstance(result, ParsedDocument)
        assert "标题" in result.content
        assert "**" not in result.content

    @pytest.mark.asyncio
    async def test_parse_with_metadata(self, parser, temp_txt_file):
        """测试带元数据的解析"""
        metadata = {"source": "test", "version": "1.0"}
        result = await parser.parse(temp_txt_file, metadata=metadata)

        assert result.metadata["source"] == "test"
        assert result.metadata["version"] == "1.0"
        assert result.metadata["file_name"] == "test.txt"

    def test_get_parser_singleton(self):
        """测试全局解析器单例"""
        parser1 = get_parser()
        parser2 = get_parser()

        assert parser1 is parser2


class TestDocumentParserPdf:
    """PDF 解析器测试（Mock）"""

    @pytest.mark.asyncio
    async def test_parse_pdf(self, tmp_path):
        """测试 PDF 文件解析（使用 Mock）"""
        from ragent.infra.ingestion.parser import DocumentParser

        mock_pdf_reader = MagicMock()
        mock_page1 = MagicMock()
        mock_page1.extract_text.return_value = "PDF 第一页内容"
        mock_page2 = MagicMock()
        mock_page2.extract_text.return_value = "PDF 第二页内容"
        mock_pdf_reader.pages = [mock_page1, mock_page2]

        with patch("ragent.infra.ingestion.parser._parse_pdf_impl", return_value="PDF 第一页内容\n\nPDF 第二页内容"):
            parser = DocumentParser()
            pdf_file = tmp_path / "test.pdf"
            pdf_file.write_bytes(b"fake pdf content")

            result = await parser.parse(pdf_file)

            assert isinstance(result, ParsedDocument)
            assert "PDF 第一页内容" in result.content
            assert result.file_type == "pdf"


class TestDocumentParserDocx:
    """DOCX 解析器测试（Mock）"""

    @pytest.mark.asyncio
    async def test_parse_docx(self, tmp_path):
        """测试 DOCX 文件解析（使用 Mock）"""
        from ragent.infra.ingestion.parser import DocumentParser

        mock_doc = MagicMock()
        mock_para1 = MagicMock()
        mock_para1.text = "DOCX 第一段内容"
        mock_para2 = MagicMock()
        mock_para2.text = "DOCX 第二段内容"
        mock_para3 = MagicMock()
        mock_para3.text = ""
        mock_doc.paragraphs = [mock_para1, mock_para2, mock_para3]

        with patch("ragent.infra.ingestion.parser._parse_docx_impl", return_value="DOCX 第一段内容\n\nDOCX 第二段内容"):
            parser = DocumentParser()
            docx_file = tmp_path / "test.docx"
            docx_file.write_bytes(b"fake docx content")

            result = await parser.parse(docx_file)

            assert isinstance(result, ParsedDocument)
            assert "DOCX 第一段内容" in result.content
            assert result.file_type == "docx"
