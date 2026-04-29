"""
文本分块器

支持多种分块策略：按段落、按句子、按 token 数量分割。
"""

import re
from typing import Optional
from dataclasses import dataclass


@dataclass
class TextChunk:
    """文本块"""
    content: str
    chunk_index: int
    metadata: dict


class TextChunker:
    """
    文本分块器
    
    支持多种分块策略：
    - paragraph: 按段落分块
    - sentence: 按句子分块
    - token: 按 token 数量分块（需要 tiktoken）
    - fixed: 按固定字符数分块
    """
    
    def __init__(
        self,
        strategy: str = "paragraph",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        """
        初始化分块器
        
        Args:
            strategy: 分块策略（paragraph / sentence / token / fixed）
            chunk_size: 每块大小（字符数或 token 数）
            chunk_overlap: 块之间的重叠大小
        """
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk(self, text: str, metadata: Optional[dict] = None) -> list[TextChunk]:
        """
        将文本分块
        
        Args:
            text: 待分块的文本
            metadata: 元数据（会添加到每个 chunk 中）
            
        Returns:
            TextChunk 列表
        """
        if not text.strip():
            return []
        
        if self.strategy == "paragraph":
            chunks = self._chunk_by_paragraph(text)
        elif self.strategy == "sentence":
            chunks = self._chunk_by_sentence(text)
        elif self.strategy == "token":
            chunks = self._chunk_by_token(text)
        elif self.strategy == "fixed":
            chunks = self._chunk_by_fixed_size(text)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
        metadata = metadata or {}
        return [
            TextChunk(
                content=chunk,
                chunk_index=i,
                metadata={**metadata, "chunk_index": i, "total_chunks": len(chunks)},
            )
            for i, chunk in enumerate(chunks)
        ]
    
    def _chunk_by_paragraph(self, text: str) -> list[str]:
        """按段落分块"""
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            if len(current_chunk) + len(para) > self.chunk_size and current_chunk:
                chunks.append(current_chunk)
                if self.chunk_overlap > 0:
                    overlap = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap + "\n\n" + para
                else:
                    current_chunk = para
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def _chunk_by_sentence(self, text: str) -> list[str]:
        """按句子分块"""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) > self.chunk_size and current_chunk:
                chunks.append(current_chunk)
                if self.chunk_overlap > 0:
                    words = current_chunk.split()
                    overlap_words = words[-(self.chunk_overlap // 10):]
                    current_chunk = " ".join(overlap_words) + " " + sentence
                else:
                    current_chunk = sentence
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def _chunk_by_token(self, text: str) -> list[str]:
        """按 token 数量分块"""
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            raise ImportError("tiktoken is required for token-based chunking. Install with: pip install tiktoken")
        
        tokens = enc.encode(text)
        chunks = []
        
        for i in range(0, len(tokens), self.chunk_size - self.chunk_overlap):
            chunk_tokens = tokens[i:i + self.chunk_size]
            chunk_text = enc.decode(chunk_tokens)
            chunks.append(chunk_text)
        
        return chunks
    
    def _chunk_by_fixed_size(self, text: str) -> list[str]:
        """按固定字符数分块"""
        chunks = []
        
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i:i + self.chunk_size]
            chunks.append(chunk)
        
        return chunks


_chunker: Optional[TextChunker] = None


def get_chunker(
    strategy: str = "paragraph",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> TextChunker:
    """获取全局分块器实例"""
    global _chunker
    if _chunker is None:
        _chunker = TextChunker(strategy=strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return _chunker
