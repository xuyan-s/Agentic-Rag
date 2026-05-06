"""
歧义引导生成器

当意图分类置信度不足时，生成友好的引导消息，
帮助用户明确需求或从候选意图中选择。
"""

import logging
from typing import Optional

from ragent.core.prompt.loader import PromptLoader, get_builtin_prompt_loader
from ragent.infra.llm.base import ChatClient

logger = logging.getLogger(__name__)


class GuidanceGenerator:
    """
    歧义引导生成器

    当意图分类置信度低于阈值时，生成引导消息：
    - 列出可能的意图选项供用户选择
    - 询问用户以澄清模糊需求
    - 提供示例帮助用户表达

    使用方式：
        guidance = GuidanceGenerator(chat_client)
        message = await guidance.generate(query, candidate_intents)
    """

    def __init__(
        self,
        chat_client: ChatClient,
        prompt_loader: Optional[PromptLoader] = None,
    ):
        """
        初始化引导生成器

        Args:
            chat_client: LLM 聊天客户端
            prompt_loader: Prompt 模板加载器
        """
        self.chat_client = chat_client
        self.prompt_loader = prompt_loader or get_builtin_prompt_loader()

    async def generate(self, query: str, candidate_intents: list[dict]) -> str:
        """
        生成歧义引导消息

        Args:
            query: 用户原始查询
            candidate_intents: 候选意图列表，每个包含 name、display_name、description

        Returns:
            引导消息文本
        """
        if not candidate_intents:
            return "抱歉，我不太理解您的需求。能否请您详细描述一下？"

        # 如果候选意图少，直接列出选项
        if len(candidate_intents) <= 3:
            return self._format_simple_guidance(query, candidate_intents)

        # 候选意图多，调用 LLM 生成更自然的引导
        return await self._llm_guidance(query, candidate_intents)

    def _format_simple_guidance(self, query: str, candidate_intents: list[dict]) -> str:
        """
        简单引导：直接列出选项

        Args:
            query: 用户查询
            candidate_intents: 候选意图（不超过 3 个）

        Returns:
            引导消息
        """
        lines = [
            f"关于\"{query}\"，您可能是想：",
            "",
        ]
        for i, intent in enumerate(candidate_intents, 1):
            lines.append(f"{i}. {intent['display_name']} - {intent['description']}")
        lines.append("")
        lines.append("请回复数字或描述您的具体需求。")

        return "\n".join(lines)

    async def _llm_guidance(self, query: str, candidate_intents: list[dict]) -> str:
        """
        调用 LLM 生成自然引导消息

        Args:
            query: 用户查询
            candidate_intents: 候选意图列表

        Returns:
            LLM 生成的引导消息
        """
        try:
            prompt = self.prompt_loader.render(
                "guidance_prompt",
                query=query,
                candidate_intents=candidate_intents,
            )

            response = await self.chat_client.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=300,
            )

            guidance = response.strip()
            logger.info(
                "guidance_generated: query='%s' candidates=%d",
                query, len(candidate_intents),
            )
            return guidance

        except Exception as e:
            logger.error("guidance_generation_failed: %s", e)
            # 降级为简单引导
            return self._format_simple_guidance(query, candidate_intents[:3])
