"""
OpenAI 兼容 Embedding 服务实现

支持所有兼容 OpenAI Embedding API 格式的服务商（如阿里云 DashScope、MiniMax 等）。
"""

from openai import AsyncOpenAI
from ragent.infra.embedding.base import EmbeddingService


class OpenAICompatEmbeddingService(EmbeddingService):
    """
    OpenAI 兼容 Embedding 服务
    
    支持所有兼容 OpenAI Embedding API 格式的服务商。
    """
    
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        dimension: int = 1024,
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        """
        初始化 Embedding 服务
        
        Args:
            api_key: API 密钥
            base_url: API 基础 URL
            model: Embedding 模型名称
            dimension: 向量维度
            timeout: 请求超时时间（秒）
            max_retries: 最大重试次数
        """
        self.model = model
        self.dimension = dimension
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )
    
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """
        将文本转换为向量
        
        Args:
            texts: 文本列表
            
        Returns:
            向量列表，每个向量是一个浮点数列表
        """
        if not texts:
            return []
        
        response = await self.client.embeddings.create(
            model=self.model,
            input=texts,
            dimensions=self.dimension,
        )
        
        # 按索引排序（确保顺序一致）
        embeddings = sorted(
            [item.embedding for item in response.data],
            key=lambda x: response.data.index(x)
        )
        
        return embeddings
