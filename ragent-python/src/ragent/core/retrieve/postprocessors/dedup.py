"""
SimHash 去重后处理器

基于 SimHash 算法对检索结果进行去重，海明距离小于阈值的结果视为重复。
"""

import logging

import jieba

from ragent.core.retrieve.base import (
    SearchResultPostProcessor,
    SearchContext,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)


class SimHash:
    """
    SimHash 算法实现

    将文本映射为固定长度的哈希值，通过海明距离衡量相似度。
    """

    def __init__(self, hash_bits: int = 64):
        self.hash_bits = hash_bits

    def _tokenize(self, text: str) -> list[str]:
        """使用 jieba 对文本分词"""
        return [t for t in jieba.cut(text) if t.strip()]

    def compute(self, text: str) -> int:
        """
        计算文本的 SimHash 指纹

        步骤：
        1. 分词得到 token 列表
        2. 每个 token 哈希后累加到位向量
        3. 超过一半为 1 的位为 1，否则为 0，得到指纹
        """
        tokens = self._tokenize(text)
        if not tokens:
            return 0

        v = [0] * self.hash_bits

        for token in tokens:
            token_hash = hash(token)
            for i in range(self.hash_bits):
                if token_hash & (1 << i):
                    v[i] += 1
                else:
                    v[i] -= 1

        fingerprint = 0
        for i in range(self.hash_bits):
            if v[i] > 0:
                fingerprint |= (1 << i)

        return fingerprint

    @staticmethod
    def hamming_distance(hash1: int, hash2: int) -> int:
        """
        计算两个哈希的海明距离

        海明距离：两个等长字符串对应位置不同的位数
        例：0b1111 与 0b0001 的海明距离为 3
        """
        x = hash1 ^ hash2
        count = 0
        while x:
            count += 1
            x &= x - 1
        return count


class DedupPostProcessor:
    """
    SimHash 去重后处理器

    对检索结果中内容相似的文档块进行去重，保留分数最高的。

    原理：
    两个相似文本的 SimHash 指纹的海明距离较小。
    距离小于等于阈值 → 认为是重复的。
    (优化思路)
    如果两个哈希的海明距离 <= k，则它们至少有 (64 - k) 位相同。
    可以将哈希切分为 k+1 个桶，只在同桶内比较，复杂度从 O(n²) 降到近似 O(n)。
    但对于 n < 100 的检索结果（通常 top_k=20~50），O(n²) 最多 2500 次比较，
    毫秒级完成，无需过早优化。此处保持简洁实现。
    """

    name = "dedup"
    order = 1

    def __init__(self, distance_threshold: int = 3):
        """
        Args:
            distance_threshold: 海明距离阈值。距离 <= 此值视为重复。默认 3。
                               值越大去重越激进（可能误删），越小越保守（可能漏删）。
        """
        self.simhash = SimHash()
        self.distance_threshold = distance_threshold

    async def process(
        self, results: list[RetrievedChunk], context: SearchContext
    ) -> list[RetrievedChunk]:
        """
        对检索结果进行 SimHash 去重

        Args:
            results: 检索结果列表，来自多路检索通道的合并结果。
                     每个元素是 RetrievedChunk，包含 id、content、score 等。
            context: 检索上下文，包含 query（原始查询）、effective_query（重写后的查询）、intent（意图）、intent_confidence（置信度）等。

        Returns:
            去重后的检索结果列表。按 score 降序排列。

        去重策略：
        1. 按 score 降序排列结果
        2. 遍历每个结果，计算其 SimHash 指纹
        3. 与已保留结果逐一比较海明距离
        4. 若距离 <= 阈值，视为重复，丢弃
        5. 若距离 > 阈值，保留并加入已保留列表

        注意：
        - 此方法是异步的，但实际计算是 CPU 密集型同步操作。
          asyncio 只是接口约定，不涉及真正的 IO 操作。
        - 对于 n < 100 的结果集，O(n²) 比较次数毫秒级完成，无需桶优化。
        """
        if not results:
            return results

        # 按分数降序：保留高分结果，丢弃低分重复
        results_sorted = sorted(results, key=lambda x: x.score, reverse=True)

        kept: list[RetrievedChunk] = []      # 已保留的结果
        fingerprints: list[int] = []        # 对应结果的 SimHash 指纹

        for chunk in results_sorted:
            fp = self.simhash.compute(chunk.content)

            is_duplicate = False
            # 与已保留结果的指纹逐一比较
            for existing_fp in fingerprints:
                distance = SimHash.hamming_distance(fp, existing_fp)
                if distance <= self.distance_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                kept.append(chunk)
                fingerprints.append(fp)

        removed = len(results) - len(kept)
        if removed > 0:
            logger.info("dedup_removed: removed=%d kept=%d", removed, len(kept))

        return kept
