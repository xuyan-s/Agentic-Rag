"""
意图识别与引导 - 协议与数据模型

定义 IntentClassifier 协议和意图相关数据模型，
支持树形意图分类和歧义引导。
"""

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class IntentNode:
    """
    意图树节点

    用于构建层次化的意图分类体系，
    每个节点代表一个意图类别，可包含子意图。

    Attributes:
        name: 意图名称（英文标识，如 "product_inquiry"）
        display_name: 显示名称（中文，如 "产品咨询"）
        description: 意图描述，用于 LLM 分类参考
        children: 子意图列表，构成树形结构
        keywords: 关键词列表，用于快速匹配
        priority: 优先级，数值越大越优先
    """
    name: str
    display_name: str
    description: str = ""
    children: list["IntentNode"] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    priority: int = 0


@dataclass
class IntentClassification:
    """
    意图分类结果

    Attributes:
        intent: 识别到的意图名称
        display_name: 意图显示名称
        confidence: 置信度（0.0 ~ 1.0）
        reason: 分类理由
        candidate_intents: 候选意图列表（用于歧义引导）
        needs_guidance: 是否需要引导用户澄清
    """
    intent: str
    display_name: str
    confidence: float
    reason: str = ""
    candidate_intents: list[dict] = field(default_factory=list)
    needs_guidance: bool = False


@runtime_checkable
class IntentClassifier(Protocol):
    """
    意图分类器协议

    实现此协议的类负责：
    - 分析用户查询，识别意图类别
    - 计算置信度，判断是否需要歧义引导
    - 返回候选意图列表供用户选择

    典型实现：
    - TreeIntentClassifier: 基于意图树的 LLM 分类
    - KeywordClassifier: 基于关键词的快速匹配（兜底）
    """

    async def classify(self, query: str, context: dict) -> IntentClassification:
        """
        分类用户意图

        Args:
            query: 用户查询
            context: 上下文信息，通常包含 history（对话历史）

        Returns:
            IntentClassification 分类结果
        """
        ...
