from fastapi import Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from ragent.config.database import get_db_session
from ragent.common.context import UserContext, get_user_context


async def get_current_user() -> UserContext:
    ctx = get_user_context()
    if ctx is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    return ctx


async def require_admin(user: UserContext = Depends(get_current_user)):
    pass
