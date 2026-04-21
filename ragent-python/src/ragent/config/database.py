"""
SQLAlchemy 数据库引擎配置

职责：
- 创建异步数据库引擎
- 配置连接池参数
- 提供异步会话工厂
- 提供 FastAPI 依赖注入函数

使用方式：
    # 在 API 端点中注入数据库会话
    @router.get("/items")
    async def get_items(db: AsyncSession = Depends(get_db_session)):
        result = await db.execute(select(Item))
        return result.scalars().all()
"""
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from ragent.config.settings import settings

# 创建异步数据库引擎
# pool_size: 连接池基础大小
# max_overflow: 连接池最大溢出连接数
# pool_recycle: 连接回收时间（秒），防止数据库断开连接
# pool_pre_ping: 连接前检测有效性
engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,  # 开发环境打印 SQL 语句
    pool_size=10,
    max_overflow=20,
    pool_recycle=3600,
    pool_pre_ping=True,
)

# 创建异步会话工厂
# expire_on_commit=False: 提交后不使对象属性过期，避免异步访问问题
async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db_session() -> AsyncSession:
    """
    FastAPI 依赖注入函数
    
    提供数据库会话，自动处理：
    - 会话创建
    - 事务提交（成功时）
    - 事务回滚（异常时）
    - 会话关闭（最终）
    
    Yields:
        AsyncSession: 异步数据库会话
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()  # 正常结束则提交事务
        except Exception:
            await session.rollback()  # 发生异常则回滚事务
            raise
        finally:
            await session.close()  # 确保会话被关闭
