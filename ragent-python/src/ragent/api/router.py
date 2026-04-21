"""
API 路由注册

职责：
- 集中管理所有 API 路由模块
- 统一配置 API 前缀
- 便于新增路由模块

使用方式：
    新增路由时，在此文件中 import 并 include_router
"""
from fastapi import FastAPI
from ragent.config.settings import settings


def register_routes(app: FastAPI):
    """
    注册所有 API 路由到 FastAPI 应用
    
    Args:
        app: FastAPI 应用实例
    """
    # 导入各模块路由
    from ragent.api.chat import router as chat_router
    from ragent.api.knowledge import router as knowledge_router
    from ragent.api.ingestion import router as ingestion_router
    from ragent.api.intent import router as intent_router
    from ragent.api.trace import router as trace_router

    # 使用配置中的 API 前缀（如 /api/v1）
    prefix = settings.api_prefix

    # 注册路由并添加标签（用于 OpenAPI 文档分组）
    app.include_router(chat_router, prefix=f"{prefix}/chat", tags=["chat"])
    app.include_router(knowledge_router, prefix=f"{prefix}/knowledge", tags=["knowledge"])
    app.include_router(ingestion_router, prefix=f"{prefix}/ingestion", tags=["ingestion"])
    app.include_router(intent_router, prefix=f"{prefix}/intent", tags=["intent"])
    app.include_router(trace_router, prefix=f"{prefix}/trace", tags=["trace"])
