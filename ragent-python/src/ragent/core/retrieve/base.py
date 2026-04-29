"""
多路检索引擎 - 协议与数据模型

定义检索通道、后处理器协议，以及检索上下文和结果的数据模型。
"""

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class RetrievedChunk:
    """检索到的文档块"""
    id: str
    content: str
    score: float = 0.0
    metadata: dict = field(default_factory=dict)
    source: str = ""


@dataclass
class SearchContext:
    """检索上下文"""
    query: str
    rewritten_query: str = ""
    intent: str = ""
    intent_confidence: float = 0.0
    top_k: int = 10
    extra: dict = field(default_factory=dict)

    @property
    def effective_query(self) -> str:
        return self.rewritten_query or self.query


@dataclass
class SearchChannelResult:
    """单个检索通道的结果"""
    channel_name: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    elapsed_ms: float = 0.0
    error: str | None = None


@runtime_checkable
class SearchChannel(Protocol):
    """检索通道协议"""
    name: str

    def is_enabled(self, context: SearchContext) -> bool: ...
    async def search(self, context: SearchContext) -> SearchChannelResult: ...


@runtime_checkable
class SearchResultPostProcessor(Protocol):
    """检索后置处理器协议"""
    name: str
    order: int

    async def process(
        self, results: list[RetrievedChunk], context: SearchContext
    ) -> list[RetrievedChunk]: ...
