"""
统一 API 响应体

职责：
- 定义标准的 API 响应格式
- 提供成功/错误响应工厂函数
- 支持泛型数据类型
- 提供分页响应模型

响应格式：
{
    "code": 0,
    "message": "success",
    "data": {...},
    "trace_id": "xxx"
}
"""
from typing import Optional, Any, Generic, TypeVar
from pydantic import BaseModel, Field

# 泛型类型变量，用于响应数据
T = TypeVar("T")


class APIResponse(BaseModel, Generic[T]):
    """
    标准 API 响应体
    
    属性：
        code: 业务状态码，0 表示成功
        message: 响应描述信息
        data: 响应数据（支持泛型）
        trace_id: 请求追踪 ID，便于问题排查
    """
    code: int = Field(default=0, description="业务状态码，0 表示成功")
    message: str = Field(default="success", description="响应描述信息")
    data: Optional[T] = Field(default=None, description="响应数据")
    trace_id: Optional[str] = Field(default=None, description="请求追踪 ID")


class PaginatedResponse(BaseModel, Generic[T]):
    """
    分页响应体
    
    用于列表查询接口，包含分页信息
    """
    items: list[T]  # 当前页数据
    total: int  # 总记录数
    page: int  # 当前页码
    page_size: int  # 每页大小
    has_next: bool  # 是否有下一页


def success_response(
    data: Optional[T] = None,
    message: str = "success",
    trace_id: Optional[str] = None,
) -> APIResponse[T]:
    """
    创建成功响应
    
    Args:
        data: 响应数据
        message: 成功消息
        trace_id: 追踪 ID
    
    Returns:
        APIResponse: 成功响应对象
    """
    return APIResponse(code=0, message=message, data=data, trace_id=trace_id)


def error_response(
    code: int = -1,
    message: str = "error",
    trace_id: Optional[str] = None,
) -> APIResponse:
    """
    创建错误响应
    
    Args:
        code: 错误码
        message: 错误消息
        trace_id: 追踪 ID
    
    Returns:
        APIResponse: 错误响应对象
    """
    return APIResponse(code=code, message=message, trace_id=trace_id)
