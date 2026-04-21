"""
结构化日志配置

职责：
- 使用 structlog 配置结构化日志
- 支持开发环境控制台输出和生产环境 JSON 输出
- 集成上下文变量（trace_id、user_id 等）

使用方式：
    from ragent.config.logging import logger
    logger.info("user_login", user_id="123")
"""
import structlog
from ragent.config.settings import settings


def setup_logging():
    """
    配置 structlog 日志系统
    
    配置项说明：
    - merge_contextvars: 合并上下文变量到日志
    - add_log_level: 添加日志级别（INFO/WARN/ERROR）
    - StackInfoRenderer: 添加堆栈信息
    - TimeStamper: 添加 ISO 格式时间戳
    - ConsoleRenderer/JSONRenderer: 根据环境选择输出格式
    """
    # 通用日志处理器链（所有环境共用）
    shared_processors = [
        structlog.contextvars.merge_contextvars,  # 合并上下文变量
        structlog.processors.add_log_level,  # 添加日志级别
        structlog.processors.StackInfoRenderer(),  # 堆栈信息
        structlog.dev.set_exc_info,  # 异常信息
        structlog.processors.TimeStamper(fmt="iso"),  # ISO 时间戳
    ]

    # 配置 structlog
    structlog.configure(
        processors=shared_processors + [
            structlog.processors.dict_tracebacks,  # 字典格式 traceback
            # 根据 debug 模式选择控制台或 JSON 输出
            structlog.dev.ConsoleRenderer() if settings.debug else structlog.processors.JSONRenderer(),
        ],
        # 日志级别过滤器
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(__import__("logging"), settings.log_level.upper())
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,  # 禁用缓存，支持动态配置更改
    )


# 全局 logger 实例
logger = structlog.get_logger()
