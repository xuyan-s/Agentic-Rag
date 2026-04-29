"""
文档解析器

支持多种文档格式的解析：PDF、DOCX、TXT、Markdown。
统一输出为纯文本内容。
"""

import re
from io import BytesIO
from pathlib import Path
from typing import Optional
from dataclasses import dataclass


@dataclass
class ParsedDocument:
    """解析后的文档"""
    content: str
    metadata: dict
    file_path: str
    file_type: str


async def _parse_pdf_impl(source: Path | bytes) -> str:
    """PDF 解析实现"""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf is required for PDF parsing. Install with: pip install pypdf")
    
    if isinstance(source, bytes):
        reader = PdfReader(BytesIO(source))
    else:
        reader = PdfReader(source)
    
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    
    return "\n\n".join(text_parts)


async def _parse_docx_impl(source: Path | bytes) -> str:
    """DOCX 解析实现"""
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx is required for DOCX parsing. Install with: pip install python-docx")
    
    if isinstance(source, bytes):
        doc = Document(BytesIO(source))
    else:
        doc = Document(source)
    
    text_parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            text_parts.append(para.text)
    
    return "\n\n".join(text_parts)


class DocumentParser:
    """
    文档解析器
    
    支持 PDF、DOCX、TXT、Markdown 格式的文档解析。
    根据文件扩展名自动选择对应的解析器。
    """
    
    SUPPORTED_EXTENSIONS = {
        ".pdf": "pdf",
        ".docx": "docx",
        ".doc": "docx",
        ".txt": "text",
        ".md": "markdown",
        ".markdown": "markdown",
    }
    
    def __init__(self):
        self._parsers = {}
        self._register_parsers()
    
    def _register_parsers(self):
        """注册所有支持的解析器"""
        self._parsers["pdf"] = self._parse_pdf
        self._parsers["docx"] = self._parse_docx
        self._parsers["text"] = self._parse_text
        self._parsers["markdown"] = self._parse_markdown
    
    async def parse(self, file_path: str | Path, metadata: Optional[dict] = None) -> ParsedDocument:
        """
        解析文档
        
        Args:
            file_path: 文件路径
            metadata: 额外元数据
            
        Returns:
            ParsedDocument 解析后的文档对象
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        ext = file_path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}. Supported: {list(self.SUPPORTED_EXTENSIONS.keys())}")
        
        file_type = self.SUPPORTED_EXTENSIONS[ext]
        parser_func = self._parsers[file_type]
        
        content = await parser_func(file_path)
        
        default_metadata = {
            "file_name": file_path.name,
            "file_size": file_path.stat().st_size,
            "file_type": file_type,
        }
        if metadata:
            default_metadata.update(metadata)
        
        return ParsedDocument(
            content=content,
            metadata=default_metadata,
            file_path=str(file_path),
            file_type=file_type,
        )
    
    async def parse_bytes(self, content: bytes, file_name: str, metadata: Optional[dict] = None) -> ParsedDocument:
        """
        解析字节流内容
        
        Args:
            content: 文件字节流
            file_name: 文件名（用于判断类型）
            metadata: 额外元数据
            
        Returns:
            ParsedDocument 解析后的文档对象
        """
        ext = Path(file_name).suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}")
        
        file_type = self.SUPPORTED_EXTENSIONS[ext]
        parser_func = self._parsers[file_type]
        
        text_content = await parser_func(content)
        
        default_metadata = {
            "file_name": file_name,
            "file_size": len(content),
            "file_type": file_type,
        }
        if metadata:
            default_metadata.update(metadata)
        
        return ParsedDocument(
            content=text_content,
            metadata=default_metadata,
            file_path=file_name,
            file_type=file_type,
        )
    
    async def _parse_pdf(self, source: Path | bytes) -> str:
        """解析 PDF 文件"""
        return await _parse_pdf_impl(source)
    
    async def _parse_docx(self, source: Path | bytes) -> str:
        """解析 DOCX 文件"""
        return await _parse_docx_impl(source)
    
    async def _parse_text(self, source: Path | bytes) -> str:
        """解析 TXT 文件"""
        if isinstance(source, bytes):
            return source.decode("utf-8")
        return source.read_text(encoding="utf-8")
    
    async def _parse_markdown(self, source: Path | bytes) -> str:
        """解析 Markdown 文件（去除标记，保留纯文本）"""
        if isinstance(source, bytes):
            content = source.decode("utf-8")
        else:
            content = source.read_text(encoding="utf-8")
        
        content = re.sub(r'#{1,6}\s', '', content)
        content = re.sub(r'\*\*(.+?)\*\*', r'\1', content)
        content = re.sub(r'\*(.+?)\*', r'\1', content)
        content = re.sub(r'`{1,3}(.+?)`{1,3}', r'\1', content)
        content = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', content)
        content = re.sub(r'!\[([^\]]*)\]\([^)]+\)', r'\1', content)
        content = re.sub(r'^[-*]\s', '', content, flags=re.MULTILINE)
        content = re.sub(r'^>\s', '', content, flags=re.MULTILINE)
        
        return content.strip()


_parser: Optional[DocumentParser] = None


def get_parser() -> DocumentParser:
    """获取全局文档解析器实例"""
    global _parser
    if _parser is None:
        _parser = DocumentParser()
    return _parser
