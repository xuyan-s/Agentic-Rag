"""
错误码体系与自定义异常

职责：
- 定义完整的错误码体系（RAG_1xxx ~ RAG_9xxx）
- 提供分层异常类，便于精确捕获和处理
- 支持错误详情附加信息

错误码分类：
- RAG_1xxx: 检索相关错误
- RAG_2xxx: LLM 调用相关错误
- RAG_3xxx: 知识库/入库相关错误
- RAG_4xxx: 会话/记忆相关错误
- RAG_5xxx: MCP 工具相关错误
- RAG_9xxx: 系统级错误（限流、内部错误等）
"""
from enum import Enum
from typing import Optional


class ErrorCode(str, Enum):
    """
    错误码枚举
    
    使用字符串类型，便于日志记录和 API 响应
    """
    # 检索相关错误 (1xxx)
    RETRIEVAL_CHANNEL_UNAVAILABLE = "RAG_1001"  # 检索通道不可用
    SEARCH_ENGINE_ERROR = "RAG_1002"  # 搜索引擎错误
    RERANK_FAILED = "RAG_1003"  # 重排序失败

    # LLM 调用相关错误 (2xxx)
    LLM_MODEL_UNAVAILABLE = "RAG_2001"  # 模型不可用
    LLM_CIRCUIT_OPEN = "RAG_2002"  # 熔断器打开
    LLM_TIMEOUT = "RAG_2003"  # 模型调用超时
    LLM_RATE_LIMITED = "RAG_2004"  # 模型限流

    # 知识库/入库相关错误 (3xxx)
    DOCUMENT_PARSE_FAILED = "RAG_3001"  # 文档解析失败
    INGESTION_PIPELINE_ERROR = "RAG_3002"  # 入库流水线错误
    KNOWLEDGE_BASE_NOT_FOUND = "RAG_3003"  # 知识库不存在

    # 会话/记忆相关错误 (4xxx)
    SESSION_NOT_FOUND = "RAG_4001"  # 会话不存在
    MEMORY_EXPIRED = "RAG_4002"  # 记忆已过期

    # MCP 工具相关错误 (5xxx)
    MCP_TOOL_TIMEOUT = "RAG_5001"  # 工具执行超时
    MCP_TOOL_ERROR = "RAG_5002"  # 工具执行错误
    MCP_SERVER_UNAVAILABLE = "RAG_5003"  # MCP 服务不可用

    # 系统级错误 (9xxx)
    RATE_LIMIT_EXCEEDED = "RAG_9001"  # 超过限流阈值
    QUEUE_FULL = "RAG_9002"  # 队列已满
    INTERNAL_SERVER_ERROR = "RAG_9999"  # 内部服务器错误


class RAGException(Exception):
    """
    RAG 系统基础异常类
    
    属性：
        code: 错误码（ErrorCode 枚举值）
        message: 错误描述信息
        details: 附加错误详情（可选）
    """
    def __init__(self, code: ErrorCode, message: str, details: Optional[dict] = None):
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(f"[{code.value}] {message}")


class RetrievalError(RAGException):
    """检索相关异常"""
    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(ErrorCode.RETRIEVAL_CHANNEL_UNAVAILABLE, message, details)


class LLMError(RAGException):
    """LLM 调用相关异常"""
    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(ErrorCode.LLM_MODEL_UNAVAILABLE, message, details)


class CircuitBreakerOpenError(LLMError):
    """熔断器打开异常，表示模型暂时不可用"""
    def __init__(self, message: str = "Model circuit breaker is open"):
        super().__init__(message)


class IngestionError(RAGException):
    """文档入库相关异常"""
    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(ErrorCode.DOCUMENT_PARSE_FAILED, message, details)


class SessionError(RAGException):
    """会话/记忆相关异常"""
    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(ErrorCode.SESSION_NOT_FOUND, message, details)


class RateLimitError(RAGException):
    """限流相关异常"""
    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(ErrorCode.RATE_LIMIT_EXCEEDED, message, details)
