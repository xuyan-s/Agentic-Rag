"""
FastAPI 应用入口

职责：
- 创建和配置 FastAPI 应用实例
- 注册中间件（CORS、日志等）
- 注册所有 API 路由
- 提供健康检查端点
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from ragent.config.settings import settings
from ragent.config.logging import setup_logging
from ragent.api.router import register_routes


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理
    
    在应用启动时执行初始化操作（如配置日志），
    在应用关闭时执行清理操作。
    """
    # 启动时初始化日志系统
    setup_logging()
    # yield 前的代码在启动时执行
    yield
    # yield 后的代码在关闭时执行（如有清理逻辑可放在这里）


def create_app() -> FastAPI:
    """
    应用工厂函数
    
    创建并配置 FastAPI 应用实例，包括：
    - 应用元信息（标题、版本）
    - CORS 中间件
    - 路由注册
    - 健康检查端点
    
    Returns:
        FastAPI: 配置完成的应用实例
    """
    # 创建 FastAPI 应用实例
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )

    # 添加 CORS 中间件，允许跨域请求
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 生产环境应限制具体域名
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册所有 API 路由
    register_routes(app)

    # 健康检查端点（不依赖任何中间件）
    @app.get("/health")
    async def health_check():
        """健康检查接口，用于负载均衡和容器探活"""
        return {"status": "ok", "version": "0.1.0"}

    return app


# 创建全局应用实例（uvicorn 启动入口）
app = create_app()
