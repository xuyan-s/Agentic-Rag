"""
树形意图分类器

基于意图树和 LLM 的意图分类实现：
1. 维护一棵层次化的意图树
2. 调用 LLM 根据意图描述进行分类
3. 支持置信度计算和歧义引导
4. 关键词快速匹配作为兜底
"""

import json
import logging
from typing import Optional

from ragent.core.intent.base import IntentClassifier, IntentNode, IntentClassification
from ragent.core.prompt.loader import PromptLoader, get_builtin_prompt_loader
from ragent.infra.llm.base import ChatClient

logger = logging.getLogger(__name__)


class TreeIntentClassifier:
    """
    树形意图分类器

    使用 LLM 对查询进行意图分类，基于预定义的意图树：
    - 将意图树结构作为上下文提供给 LLM
    - LLM 返回分类结果和置信度
    - 置信度低于阈值时触发歧义引导

    意图树示例：
        root
        ├── product_inquiry (产品咨询)
        │   ├── price_query (价格查询)
        │   └── feature_query (功能查询)
        └── after_sales (售后服务)
            ├── return_policy (退换货)
            └── repair (维修服务)
    """

    def __init__(
        self,
        chat_client: ChatClient,
        intent_tree: IntentNode,
        prompt_loader: Optional[PromptLoader] = None,
        confidence_threshold: float = 0.6,
        guidance_threshold: float = 0.4,
    ):
        """
        初始化树形意图分类器

        Args:
            chat_client: LLM 聊天客户端
            intent_tree: 意图树根节点
            prompt_loader: Prompt 模板加载器
            confidence_threshold: 高置信度阈值（>= 此值视为明确）
            guidance_threshold: 低置信度阈值（< 此值触发引导）
        """
        self.chat_client = chat_client
        self.intent_tree = intent_tree
        self.prompt_loader = prompt_loader or get_builtin_prompt_loader()
        self.confidence_threshold = confidence_threshold
        self.guidance_threshold = guidance_threshold

    async def classify(self, query: str, context: dict) -> IntentClassification:
        """
        分类用户意图

        流程：
        1. 先尝试关键词快速匹配
        2. 关键词未命中则调用 LLM 分类
        3. 根据置信度判断是否需要歧义引导

        Args:
            query: 用户查询
            context: 上下文字典，通常包含 history

        Returns:
            IntentClassification 分类结果
        """
        # 第一步：关键词快速匹配
        keyword_match = self._keyword_match(query)
        if keyword_match:
            logger.info(
                "intent_keyword_match: query='%s' intent=%s confidence=0.8",
                query, keyword_match.name,
            )
            return IntentClassification(
                intent=keyword_match.name,
                display_name=keyword_match.display_name,
                confidence=0.8,
                reason="关键词匹配",
            )

        # 第二步：LLM 分类
        return await self._llm_classify(query, context)

    async def _llm_classify(self, query: str, context: dict) -> IntentClassification:
        """
        调用 LLM 进行意图分类

        Args:
            query: 用户查询
            context: 上下文

        Returns:
            IntentClassification 分类结果
        """
        # 构建意图列表（扁平化）
        intents = self._flatten_intents(self.intent_tree)

        # 构建分类 Prompt
        history = context.get("history", [])
        prompt = self.prompt_loader.render(
            "intent_classifier",
            query=query,
            intents=intents,
            history=history,
        )

        try:
            response = await self.chat_client.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=300,
            )

            result = self._parse_classification(response, intents)

            # 判断是否需要歧义引导
            if result.confidence < self.guidance_threshold:
                result.needs_guidance = True
                result.candidate_intents = [
                    {"name": i["name"], "display_name": i["display_name"], "description": i["description"]}
                    for i in intents[:5]  # 取前 5 个作为候选
                ]
                logger.info(
                    "intent_guidance_needed: query='%s' confidence=%.2f",
                    query, result.confidence,
                )
            elif result.confidence < self.confidence_threshold:
                logger.info(
                    "intent_low_confidence: query='%s' intent=%s confidence=%.2f",
                    query, result.intent, result.confidence,
                )

            return result

        except Exception as e:
            logger.error("intent_classification_failed: %s", e)
            return IntentClassification(
                intent="unknown",
                display_name="未知意图",
                confidence=0.0,
                reason=f"分类失败: {e}",
                needs_guidance=True,
            )

    def _keyword_match(self, query: str) -> Optional[IntentNode]:
        """
        关键词快速匹配

        遍历意图树的所有节点，检查查询是否包含节点的关键词。
        返回匹配到的最高优先级节点。

        Args:
            query: 用户查询

        Returns:
            匹配到的意图节点，未匹配返回 None
        """
        query_lower = query.lower()
        matches = []

        def traverse(node: IntentNode):
            for keyword in node.keywords:
                if keyword.lower() in query_lower:
                    matches.append(node)
                    break
            for child in node.children:
                traverse(child)

        traverse(self.intent_tree)

        if matches:
            # 返回优先级最高的匹配
            return max(matches, key=lambda n: n.priority)
        return None

    def _flatten_intents(self, root: IntentNode) -> list[dict]:
        """
        将意图树扁平化为列表

        Args:
            root: 意图树根节点

        Returns:
            意图字典列表，每个包含 name、display_name、description
        """
        result = []

        def traverse(node: IntentNode, depth: int = 0):
            result.append({
                "name": node.name,
                "display_name": node.display_name,
                "description": node.description,
                "depth": depth,
            })
            for child in node.children:
                traverse(child, depth + 1)

        traverse(root)
        return result

    def _parse_classification(self, response: str, intents: list[dict]) -> IntentClassification:
        """
        解析 LLM 的分类结果

        期望 LLM 返回 JSON 格式：
        {"intent": "...", "confidence": 0.95, "reason": "..."}

        Args:
            response: LLM 输出
            intents: 可用意图列表（用于校验）

        Returns:
            IntentClassification 对象
        """
        intent_names = {i["name"] for i in intents}

        # 尝试 JSON 解析
        try:
            result = json.loads(response.strip())
            intent_name = result.get("intent", "unknown")
            confidence = float(result.get("confidence", 0.0))
            reason = result.get("reason", "")

            # 校验意图名称是否合法
            if intent_name not in intent_names:
                logger.warning("intent_invalid: %s not in allowed intents", intent_name)
                intent_name = "unknown"
                confidence = 0.0

            # 查找显示名称
            display_name = intent_name
            for i in intents:
                if i["name"] == intent_name:
                    display_name = i["display_name"]
                    break

            return IntentClassification(
                intent=intent_name,
                display_name=display_name,
                confidence=max(0.0, min(1.0, confidence)),
                reason=reason,
            )

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("intent_parse_failed: %s response='%s'", e, response[:100])
            # 尝试从文本中提取意图名称
            for intent_name in intent_names:
                if intent_name in response:
                    display_name = intent_name
                    for i in intents:
                        if i["name"] == intent_name:
                            display_name = i["display_name"]
                            break
                    return IntentClassification(
                        intent=intent_name,
                        display_name=display_name,
                        confidence=0.5,
                        reason="从非 JSON 响应中提取",
                    )

            return IntentClassification(
                intent="unknown",
                display_name="未知意图",
                confidence=0.0,
                reason="无法解析分类结果",
            )
