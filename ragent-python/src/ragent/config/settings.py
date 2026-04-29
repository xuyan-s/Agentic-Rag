"""
Pydantic Settings 配置管理

职责：
- 定义所有应用配置项
- 从环境变量和 .env 文件自动加载配置
- 提供类型安全的配置访问

使用方式：
    from ragent.config.settings import settings
    print(settings.database_url)
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """
    应用配置类
    
    使用 Pydantic Settings 实现：
    - 环境变量自动解析
    - 类型验证
    - 默认值设置
    """
    # 指定 .env 文件路径和编码
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,  # 环境变量名不区分大小写
    )

    # ===== 应用基础配置 =====
    app_name: str = "ragent-python"
    app_env: str = "development"  # development / production
    debug: bool = False
    secret_key: str = "change-me-in-production"
    api_prefix: str = "/api/v1"  # API 路由前缀

    # ===== 服务器配置 =====
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4

    # ===== 数据库配置 =====
    # PostgreSQL 异步连接 URL
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/ragent_db"

    # ===== Redis 配置 =====
    redis_url: str = "redis://localhost:6379/0"
    redis_cache_ttl: int = 1800  # 缓存过期时间（秒）

    # ===== Milvus 向量数据库配置 =====
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection_name: str = "ragent_chunks"

    # ===== LLM 主模型配置 =====
    llm_primary_model: str = "MiniMax-M2.5"
    llm_primary_api_key: str = ""
    llm_primary_base_url: str = "https://api.minimaxi.com/anthropic"
    llm_primary_provider: str = "anthropic"  # anthropic / openai / ollama

    # ===== LLM 备用模型配置（降级链） =====
    llm_fallback_model: str = "qwen-plus"
    llm_fallback_api_key: str = ""
    llm_fallback_base_url: str = ""
    llm_fallback_provider: str = "openai"

    # ===== Ollama 本地模型配置（开发环境） =====
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    # ===== Embedding 向量模型配置 =====
    embedding_model: str = "text-embedding-v3"
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_dimension: int = 1024  # 向量维度

    # ===== Rerank 重排序模型配置 =====
    rerank_model: str = "rerank-v2"
    rerank_api_key: str = ""
    rerank_base_url: str = ""

    # ===== MinIO 对象存储配置 =====
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket_name: str = "ragent-docs"
    minio_use_ssl: bool = False

    # ===== Celery 消息队列配置 =====
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # ===== 限流配置 =====
    rate_limit_max_requests: int = 10  # 时间窗口内最大请求数
    rate_limit_window_seconds: int = 60  # 时间窗口（秒）
    chat_queue_max_size: int = 20  # 排队最大长度
    chat_queue_timeout_seconds: int = 120  # 排队超时时间（秒）

    # ===== 会话记忆配置 =====
    memory_window_size: int = 4  # 滑动窗口大小（对话轮数）
    memory_summary_ttl: int = 1800  # 摘要缓存过期时间（秒）

    # ===== 文档入库配置 =====
    ingestion_chunk_strategy: str = "paragraph"  # paragraph / sentence / token / fixed
    ingestion_chunk_size: int = 500  # 每块大小（字符数或 token 数）
    ingestion_chunk_overlap: int = 50  # 块之间重叠大小
    ingestion_supported_types: list[str] = ["pdf", "docx", "txt", "md", "markdown"]

    # ===== 日志配置 =====
    log_level: str = "DEBUG"
    log_format: str = "json"  # json / console


# 全局单例实例
settings = Settings()
