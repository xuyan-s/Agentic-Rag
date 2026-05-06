"""
问题重写与拆分 - 协议与数据模型

定义 QueryRewriter 协议，支持：
- 查询重写：将含指代、省略的查询补全为独立查询
- 查询拆分：将复杂问题拆分为多个子问题
"""

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class RewriteResult:
    """
    查询重写结果

    Attributes:
        original_query: 原始查询
        rewritten_queries: 重写后的查询列表（通常 1 个，拆分后多个）
        is_rewritten: 是否发生了重写
        is_split: 是否被拆分为多个子问题
        reason: 重写/拆分原因说明
    """
    original_query: str
    rewritten_queries: list[str] = field(default_factory=list)
    is_rewritten: bool = False
    is_split: bool = False
    reason: str = ""


@runtime_checkable
class QueryRewriter(Protocol):
    """
    查询重写器协议

    实现此协议的类负责：
    - 识别查询中的指代词和省略，补全上下文
    - 将复杂查询拆分为多个可独立检索的子查询
    - 保持原始查询意图不变

    典型实现：
    - LLMRewriter: 调用 LLM 进行重写和拆分
    - RuleRewriter: 基于规则的重写（如替换指代词）
    """

    async def rewrite(self, query: str, context: dict) -> RewriteResult:
        """
        重写查询

        Args:
            query: 用户原始查询
            context: 上下文信息，通常包含 history（对话历史）

        Returns:
            RewriteResult 重写结果
        """
        ...
