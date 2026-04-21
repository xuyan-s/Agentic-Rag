"""
对话 API 路由

职责：
- 提供用户对话接口（同步和流式）
- 接收用户问题，返回 RAG 回答
- 支持会话上下文连续性

端点：
- POST /chat/send - 同步对话
- POST /chat/stream - SSE 流式对话
"""
from fastapi import APIRouter, Depends
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncSession

from ragent.config.database import get_db_session
from ragent.schemas.chat import ChatRequest, ChatResponse
from ragent.common.response import success_response

router = APIRouter()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """数据库会话依赖注入"""
    async for session in get_db_session():
        yield session


@router.post("/send", response_model=ChatResponse)
async def send_message(request: ChatRequest, db: AsyncSession = Depends(get_db)):
    """
    同步对话接口
    
    接收用户问题，返回完整回答。
    适用于不需要实时展示回答的场景。
    """
    # TODO: 实现 RAG 对话编排逻辑
    return success_response(data={"message": "Chat endpoint ready"})


@router.post("/stream")
async def stream_message(request: ChatRequest, db: AsyncSession = Depends(get_db)):
    """
    SSE 流式对话接口
    
    使用 Server-Sent Events 实时推送回答内容。
    适用于需要打字机效果的场景。
    """
    # TODO: 实现 SSE 流式输出逻辑
    pass
