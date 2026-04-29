"""
OpenAI 兼容 Embedding 服务实现

支持所有兼容 OpenAI Embedding API 格式的服务商（如阿里云 DashScope、MiniMax 等）。
支持文本和图片的多模态向量化。
"""

import base64
from pathlib import Path
from typing import Union

from openai import AsyncOpenAI
from ragent.infra.embedding.base import EmbeddingService


class OpenAICompatEmbeddingService(EmbeddingService):
    """
    OpenAI 兼容 Embedding 服务
    
    支持所有兼容 OpenAI Embedding API 格式的服务商。
    支持文本和图片的多模态向量化。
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
    
    async def embed_text(self, texts: list[str]) -> list[list[float]]:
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
        
        return [item.embedding for item in response.data]
    
    async def embed_image(self, images: list[Union[str, bytes, Path]]) -> list[list[float]]:
        """
        将图片转换为向量
        
        Args:
            images: 图片列表，支持以下格式：
                - str: base64 编码或图片 URL
                - bytes: 图片二进制数据
                - Path: 图片文件路径
            
        Returns:
            向量列表，每个向量是一个浮点数列表
        """
        if not images:
            return []
        
        encoded_images = []
        for img in images:
            encoded_images.append(self._encode_image(img))
        
        response = await self.client.embeddings.create(
            model=self.model,
            input=encoded_images,
            dimensions=self.dimension,
        )
        
        return [item.embedding for item in response.data]
    
    async def embed(self, inputs: list[Union[str, bytes, Path]]) -> list[list[float]]:
        """
        将输入转换为向量（自动识别文本或图片）
        
        Args:
            inputs: 输入列表，支持文本和图片混合
                - str: 文本内容或 base64 编码的图片
                - bytes: 图片二进制数据
                - Path: 图片文件路径
            
        Returns:
            向量列表，每个向量是一个浮点数列表
        """
        if not inputs:
            return []
        
        IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
        
        encoded_inputs = []
        for inp in inputs:
            if isinstance(inp, Path):
                if inp.suffix.lower() in IMAGE_EXTENSIONS:
                    encoded_inputs.append(self._encode_image(inp))
                else:
                    encoded_inputs.append(inp.read_text(encoding="utf-8"))
            elif isinstance(inp, bytes):
                # bytes 默认当作图片处理（文本应使用 str 类型）
                encoded_inputs.append(self._encode_image(inp))
            elif isinstance(inp, str):
                if inp.startswith(("data:image", "http://", "https://")):
                    encoded_inputs.append(self._encode_image(inp))
                else:
                    encoded_inputs.append(inp)
            else:
                encoded_inputs.append(inp)
        
        response = await self.client.embeddings.create(
            model=self.model,
            input=encoded_inputs,
            dimensions=self.dimension,
        )
        
        return [item.embedding for item in response.data]
    
    def _encode_image(self, image: Union[str, bytes, Path]) -> str:
        """
        将图片编码为 base64 格式
        
        Args:
            image: 图片数据
                - str: 已经是 base64 编码或 URL，直接返回
                - bytes: 图片二进制数据，转为 base64
                - Path: 图片文件路径，读取后转为 base64
            
        Returns:
            base64 编码的图片字符串
        """
        if isinstance(image, str):
            if image.startswith(("data:image", "http://", "https://")):
                return image
            return image
        
        if isinstance(image, bytes):
            return f"data:image/jpeg;base64,{base64.b64encode(image).decode('utf-8')}"
        
        if isinstance(image, Path):
            with open(image, "rb") as f:
                image_bytes = f.read()
            return f"data:image/jpeg;base64,{base64.b64encode(image_bytes).decode('utf-8')}"
        
        raise ValueError(f"Unsupported image type: {type(image)}")
