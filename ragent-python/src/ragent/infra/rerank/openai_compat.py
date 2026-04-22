"""
OpenAI 兼容 Rerank 服务实现

支持所有兼容 OpenAI API 格式的 Rerank 服务。
"""

from typing import Any

import httpx
from ragent.infra.rerank.base import RerankService


class OpenAICompatRerankService(RerankService):
    """
    OpenAI 兼容 Rerank 服务
    
    通过 HTTP API 调用 Rerank 服务。
    """
    
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        """
        初始化 Rerank 服务
        
        Args:
            api_key: API 密钥
            base_url: API 基础 URL
            model: Rerank 模型名称
            timeout: 请求超时时间（秒）
            max_retries: 最大重试次数
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
    
    async def rerank(self, query: str, documents: list) -> list:
        """
        对文档进行重排序
        
        Args:
            query: 查询语句
            documents: 文档列表，格式为 [{"content": "..."}, ...]
            
        Returns:
            排序后的文档列表，每个文档包含 relevance_score 字段
        """
        if not documents:
            return []
        
        # 提取文档内容
        texts = [doc.get("content", "") for doc in documents]
        
        # 构建请求体
        payload = {
            "model": self.model,
            "query": query,
            "documents": texts,
        }
        
        # 发送请求
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/rerank",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            result = response.json()
        
        # 解析结果
        reranked = []
        for item in result.get("results", []):
            index = item.get("index", 0)
            score = item.get("relevance_score", 0.0)
            doc = documents[index].copy()
            doc["relevance_score"] = score
            reranked.append(doc)
        
        # 按相关性分数降序排序
        reranked.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
        
        return reranked
