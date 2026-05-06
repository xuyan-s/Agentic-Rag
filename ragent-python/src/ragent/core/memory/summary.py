"""
LLM 摘要生成器

当对话历史超过阈值时，调用 LLM 生成会话摘要，
将多轮对话压缩为一段精炼的摘要文本。
"""

import logging
from typing import Optional

from ragent.core.memory.base import Message, ConversationSummary
from ragent.infra.llm.base import ChatClient

logger = logging.getLogger(__name__)


SUMMARY_PROMPT = """请对以下对话历史生成一段简洁的摘要，要求：
1. 保留用户的核心需求和关键信息
2. 保留系统已经提供的解决方案或回答要点
3. 忽略寒暄、重复和无关内容
4. 摘要长度控制在 200 字以内

对话历史：
{history}

请直接输出摘要内容，不要添加任何前缀或解释。"""


class LLMSummaryGenerator:
    """
    LLM 驱动的会话摘要生成器

    将多轮对话历史提交给 LLM，生成一段精炼摘要。
    摘要用于替换早期消息，减少后续对话的 Token 消耗。

    使用方式：
        generator = LLMSummaryGenerator(chat_client)
        summary = await generator.generate(messages)
        await memory.save_summary(user_id, conv_id, summary)
    """

    def __init__(
        self,
        chat_client: ChatClient,
        prompt_template: str = SUMMARY_PROMPT,
        max_history_messages: int = 10,
    ):
        """
        初始化摘要生成器

        Args:
            chat_client: LLM 聊天客户端
            prompt_template: 摘要生成 Prompt 模板，需包含 {history} 占位符
            max_history_messages: 单次摘要的最大消息数
        """
        self.chat_client = chat_client
        self.prompt_template = prompt_template
        self.max_history_messages = max_history_messages

    def _format_history(self, messages: list[Message]) -> str:
        """
        将消息列表格式化为对话历史文本

        Args:
            messages: 消息列表

        Returns:
            格式化的对话历史字符串
        """
        lines = []
        for msg in messages:
            if msg.role == "user":
                lines.append(f"用户：{msg.content}")
            elif msg.role == "assistant":
                lines.append(f"助手：{msg.content}")
            elif msg.role == "system":
                # 跳过系统消息（如之前的摘要）
                continue
        return "\n".join(lines)

    async def generate(self, messages: list[Message]) -> Optional[ConversationSummary]:
        """
        生成会话摘要

        对**最早的未压缩消息**生成摘要。
        典型调用场景：滑动窗口溢出后，外部将早期消息传入生成摘要，
        然后通过 save_summary() 将摘要和剩余消息一并写入存储。

        Args:
            messages: 需要摘要的消息列表（**早期消息**，不含最近的窗口内消息）

        Returns:
            ConversationSummary 对象，生成失败返回 None
        """
        if not messages:
            return None

        # 限制消息数量，避免 Prompt 过长（取最早的消息）
        target_messages = messages[:self.max_history_messages]
        history_text = self._format_history(target_messages)

        prompt = self.prompt_template.format(history=history_text)

        try:
            summary_text = await self.chat_client.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300,
            )

            summary = ConversationSummary(
                content=summary_text.strip(),
                message_count=len(messages),
            )

            logger.info(
                "summary_generated: messages=%d summary_len=%d",
                len(messages), len(summary_text),
            )
            return summary

        except Exception as e:
            logger.error("summary_generation_failed: %s", e)
            return None

    async def should_summarize(self, messages: list[Message], threshold: int = 8) -> bool:
        """
        判断是否需要生成摘要

        Args:
            messages: 当前消息列表
            threshold: 消息数阈值，超过则建议生成摘要

        Returns:
            是否需要生成摘要
        """
        return len(messages) >= threshold
