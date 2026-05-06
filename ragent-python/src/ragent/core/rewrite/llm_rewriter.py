"""
LLM 驱动的问题重写器

调用 LLM 对查询进行重写和拆分：
1. 指代消解：将"它"、"这个"等替换为具体实体
2. 上下文补全：补充省略的主语、宾语
3. 复杂问题拆分：将多条件查询拆分为独立子问题
"""

import json
import logging
import re
from typing import Optional

from ragent.core.rewrite.base import QueryRewriter, RewriteResult
from ragent.core.prompt.loader import PromptLoader, get_builtin_prompt_loader
from ragent.infra.llm.base import ChatClient

logger = logging.getLogger(__name__)


class LLMRewriter:
    """
    LLM 查询重写器

    使用 LLM 进行查询重写和拆分，支持两种模式：
    - rewrite: 将含指代的查询补全为独立查询
    - split: 将复杂查询拆分为多个子查询

    工作流程：
    1. 构建 Prompt（包含对话历史和重写规则）
    2. 调用 LLM 生成重写结果
    3. 解析 LLM 输出，提取重写后的查询
    4. 如果未发生重写，返回原始查询
    """

    def __init__(
        self,
        chat_client: ChatClient,
        prompt_loader: Optional[PromptLoader] = None,
        enable_split: bool = True,
        split_threshold: int = 30,
    ):
        """
        初始化 LLM 重写器

        Args:
            chat_client: LLM 聊天客户端
            prompt_loader: Prompt 模板加载器，None 使用内置模板
            enable_split: 是否启用查询拆分
            split_threshold: 查询长度阈值，超过则尝试拆分
        """
        self.chat_client = chat_client
        self.prompt_loader = prompt_loader or get_builtin_prompt_loader()
        self.enable_split = enable_split
        self.split_threshold = split_threshold

    async def rewrite(self, query: str, context: dict) -> RewriteResult:
        """
        重写查询

        根据对话历史补全查询，必要时拆分为子问题。

        Args:
            query: 用户原始查询
            context: 上下文字典，通常包含：
                - history: list[Message] 对话历史
                - enable_split: bool 是否允许拆分（覆盖全局配置）

        Returns:
            RewriteResult 重写结果
        """
        history = context.get("history", [])

        # 第一步：指代消解和上下文补全
        rewritten = await self._rewrite_query(query, history)

        if not rewritten or rewritten == query:
            # 无需重写，检查是否需要拆分
            if self.enable_split and context.get("enable_split", True):
                if len(query) >= self.split_threshold:
                    return await self._split_query(query, history)
            return RewriteResult(
                original_query=query,
                rewritten_queries=[query],
                is_rewritten=False,
                reason="查询已独立完整，无需重写",
            )

        # 重写了，再检查是否需要拆分重写后的查询
        if self.enable_split and context.get("enable_split", True):
            if len(rewritten) >= self.split_threshold:
                split_result = await self._split_query(rewritten, history)
                if split_result.is_split:
                    return split_result

        return RewriteResult(
            original_query=query,
            rewritten_queries=[rewritten],
            is_rewritten=True,
            reason="补全了指代和省略",
        )

    async def _rewrite_query(self, query: str, history: list) -> Optional[str]:
        """
        调用 LLM 进行查询重写（指代消解）

        Args:
            query: 原始查询
            history: 对话历史

        Returns:
            重写后的查询，无需重写返回 None
        """
        try:
            prompt = self.prompt_loader.render(
                "question_rewrite",
                query=query,
                history=history,
            )

            response = await self.chat_client.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500,
            )

            rewritten = response.strip()

            # 如果 LLM 返回"无需修改"等提示，视为未重写
            if self._is_no_rewrite_signal(rewritten):
                return None

            # 清理可能的引号包裹
            rewritten = rewritten.strip('"').strip("'")

            logger.info("query_rewritten: original='%s' rewritten='%s'", query, rewritten)
            return rewritten

        except Exception as e:
            logger.error("rewrite_failed: %s", e)
            return None

    async def _split_query(self, query: str, history: list) -> RewriteResult:
        """
        调用 LLM 进行查询拆分

        将复杂查询拆分为多个可独立检索的子查询。

        Args:
            query: 原始查询
            history: 对话历史

        Returns:
            RewriteResult，is_split=True 表示发生了拆分
        """
        split_prompt = f"""你是一个查询拆分助手。请将以下复杂查询拆分为多个独立的子查询。

规则：
1. 每个子查询应该可以独立检索和回答
2. 子查询之间不要重复
3. 尽量保持子查询简洁
4. 如果查询不需要拆分，请直接返回原查询

用户查询：{query}

请输出 JSON 数组格式，每个元素是一个子查询字符串：
["子查询1", "子查询2", ...]

如果无需拆分，输出：["{query}"]"""

        try:
            response = await self.chat_client.chat(
                messages=[{"role": "user", "content": split_prompt}],
                temperature=0.1,
                max_tokens=500,
            )

            sub_queries = self._parse_split_result(response, query)

            if len(sub_queries) > 1:
                logger.info(
                    "query_split: original='%s' sub_queries=%d",
                    query, len(sub_queries),
                )
                return RewriteResult(
                    original_query=query,
                    rewritten_queries=sub_queries,
                    is_rewritten=True,
                    is_split=True,
                    reason=f"拆分为 {len(sub_queries)} 个子问题",
                )

            return RewriteResult(
                original_query=query,
                rewritten_queries=[query],
                is_rewritten=False,
                reason="查询无需拆分",
            )

        except Exception as e:
            logger.error("split_failed: %s", e)
            return RewriteResult(
                original_query=query,
                rewritten_queries=[query],
                is_rewritten=False,
                reason="拆分失败，使用原始查询",
            )

    def _is_no_rewrite_signal(self, text: str) -> bool:
        """
        判断 LLM 输出是否表示"无需重写"

        Args:
            text: LLM 输出文本

        Returns:
            是否表示无需重写
        """
        signals = [
            "无需修改",
            "无需重写",
            "已经完整",
            "无需更改",
            "no need to rewrite",
            "already complete",
            "无需",
        ]
        lower = text.lower()
        return any(s in lower for s in signals) or text == ""

    def _parse_split_result(self, response: str, fallback: str) -> list[str]:
        """
        解析 LLM 的拆分结果

        Args:
            response: LLM 输出的 JSON 字符串
            fallback: 解析失败时的回退值

        Returns:
            子查询列表
        """
        # 尝试提取 JSON 数组
        try:
            # 先尝试直接解析
            result = json.loads(response.strip())
            if isinstance(result, list):
                return [str(q).strip() for q in result if q]
        except json.JSONDecodeError:
            pass

        # 尝试从代码块中提取
        code_block_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', response, re.DOTALL)
        if code_block_match:
            try:
                result = json.loads(code_block_match.group(1))
                if isinstance(result, list):
                    return [str(q).strip() for q in result if q]
            except json.JSONDecodeError:
                pass

        # 尝试按行分割
        lines = [line.strip("- *\"'").strip() for line in response.split("\n") if line.strip()]
        queries = [line for line in lines if line and not line.startswith("[") and not line.startswith("]")]
        if len(queries) > 1:
            return queries

        return [fallback]
