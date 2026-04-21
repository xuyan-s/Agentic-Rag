"""
上下文管理（用户上下文和 Trace 上下文）

职责：
- 使用 contextvars 在协程间透传上下文信息
- 提供用户身份信息（user_id, conversation_id 等）
- 提供链路追踪信息（trace_id, span_id 等）
- 避免全局变量污染，确保协程安全

使用场景：
- 中间件中设置上下文
- 业务代码中获取上下文
- 日志中自动附加 trace_id
"""
from contextvars import ContextVar
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class UserContext:
    """
    用户上下文
    
    存储当前请求的用户身份信息，
    在认证中间件中设置，在业务代码中使用
    """
    user_id: str  # 用户唯一标识
    conversation_id: Optional[str] = None  # 当前会话 ID
    tenant_id: Optional[str] = None  # 租户 ID（多租户场景）
    metadata: dict = field(default_factory=dict)  # 附加元数据


@dataclass
class TraceContext:
    """
    链路追踪上下文
    
    存储当前请求的追踪信息，用于：
    - 全链路日志关联
    - 性能分析
    - 问题排查
    """
    trace_id: str  # 全局追踪 ID
    span_id: Optional[str] = None  # 当前 span ID
    parent_span_id: Optional[str] = None  # 父 span ID
    node_name: Optional[str] = None  # 当前节点名称
    metadata: dict = field(default_factory=dict)  # 附加元数据


# 使用 ContextVar 实现协程安全的上下文存储
# default=None 表示默认无上下文
user_ctx: ContextVar[Optional[UserContext]] = ContextVar("user_ctx", default=None)
trace_ctx: ContextVar[Optional[TraceContext]] = ContextVar("trace_ctx", default=None)


def get_user_context() -> Optional[UserContext]:
    """获取当前协程的用户上下文"""
    return user_ctx.get()


def set_user_context(ctx: UserContext):
    """
    设置当前协程的用户上下文
    
    通常在认证中间件中调用
    """
    user_ctx.set(ctx)


def get_trace_context() -> Optional[TraceContext]:
    """获取当前协程的 Trace 上下文"""
    return trace_ctx.get()


def set_trace_context(ctx: TraceContext):
    """
    设置当前协程的 Trace 上下文
    
    通常在请求入口中间件中调用
    """
    trace_ctx.set(ctx)
