# Python RAG 系统 - 架构设计与 10 天实施计划



## 一、系统架构总览

### 1.1 技术栈选型

| 层面 | 技术 | 版本 | 用途 |
|------|------|------|------|
| Web 框架 | FastAPI | >=0.109.0 | REST API + SSE 流式输出 |
| ORM | SQLAlchemy | 2.0+ | 异步关系型数据库操作 |
| 数据验证 | Pydantic | v2 | 请求/响应模型 + Settings 管理 |
| 向量数据库 | Milvus / PgVector | Milvus 2.3+ / PG 15+ | 向量存储与检索 |
| 关系数据库 | PostgreSQL | 15+ | 业务数据持久化 |
| 缓存 | Redis | 5.0+ | Session / LLM 响应 / 熔断状态 |
| 消息队列 | Celery + Redis | Celery 5.3+ | 文档入库异步任务 |
| 文档解析 | Unstructured | 0.10+ | PDF / Word / HTML 解析 |
| 模板引擎 | Jinja2 | 3.1+ | Prompt 模板渲染 |
| HTTP 客户端 | httpx | 0.25+ | 异步 LLM API 调用 |
| 熔断器 | 自实现三态熔断 | - | 模型路由容错 |
| 监控 | Prometheus + OpenTelemetry | - | 指标采集 + 链路追踪 |
| 包管理 | uv | 0.1+ | 快速依赖安装与锁定 |

### 1.2 中间件服务分类

| 类别 | 组件 | 部署方式 | 说明 |
|------|------|----------|------|
| **云服务（API 调用）** | LLM 模型 | 在线 API | 百炼 / SiliconFlow / OpenAI |
| | Embedding | 在线 API 或本地 | 百炼 / SiliconFlow / Ollama |
| | Rerank | 在线 API | 百炼 Rerank |
| **开源自建（Docker 部署）** | 向量数据库 | Docker Compose | Milvus 或 PgVector |
| | 关系数据库 | Docker Compose | PostgreSQL 15+ |
| | 缓存 | Docker Compose | Redis 5+ |
| | 对象存储 | Docker Compose | MinIO (S3 兼容) |
| | 消息队列 | pip 安装 | Celery + Redis Broker |
| | 文档解析 | pip 安装 | Unstructured 本地库 |

### 1.3 成本预估与选型策略

| 阶段 | LLM | Embedding/Rerank | 向量库/DB/Redis |
|------|-----|------------------|-----------------|
| **验证期（零成本）** | Ollama 本地部署 | Ollama 本地部署 | Milvus + PG + Redis 开源版 |
| **生产期（按需付费）** | 百炼/SiliconFlow API | 百炼 API | Milvus + PG + Redis 开源版 |

---

## 二、项目目录结构

```
ragent-python/
│
├── pyproject.toml                    # 项目元数据、依赖管理
├── Makefile                          # 常用命令快捷入口
├── .env.example                      # 环境变量模板
├── .gitignore
│
├── alembic/                          # 数据库迁移
│   ├── alembic.ini
│   ├── env.py
│   └── versions/
│
├── deploy/                           # 部署相关
│   ├── docker-compose.yaml           # 本地开发环境
│   ├── docker-compose.prod.yaml      # 生产环境
│   ├── Dockerfile                    # 主服务镜像
│   ├── Dockerfile.mcp                # MCP Server 独立镜像
│   └── Makefile
│
├── docs/                             # 项目文档
│
├── scripts/                          # 运维/初始化脚本
│   ├── init_db.py
│   └── seed_data.py
│
└── src/
    └── ragent/
        ├── __init__.py
        ├── main.py                   # FastAPI 应用入口
        │
        ├── core/                     # ===== 核心领域层 =====
        │   ├── __init__.py
        │   │
        │   ├── rewrite/              # 问题重写与拆分
        │   │   ├── __init__.py
        │   │   ├── base.py           # QueryRewriter 协议类
        │   │   ├── llm_rewriter.py   # LLM 驱动的问题重写
        │   │   ├── multi_split.py    # 复杂问题拆分为子问题
        │   │   └── term_mapping.py   # 查询词归一化映射
        │   │
        │   ├── intent/               # 意图识别与引导
        │   │   ├── __init__.py
        │   │   ├── base.py           # IntentClassifier 协议类
        │   │   ├── tree_resolver.py  # 树形意图分类器
        │   │   ├── guidance.py       # 置信度不足时的歧义引导
        │   │   └── models.py         # IntentNode, SubQuestionIntent 等
        │   │
        │   ├── retrieve/             # 多路检索引擎
        │   │   ├── __init__.py
        │   │   ├── base.py           # SearchChannel, PostProcessor 协议类
        │   │   ├── engine.py         # MultiChannelRetrievalEngine
        │   │   ├── channels/         # 检索通道实现
        │   │   │   ├── __init__.py
        │   │   │   ├── vector_global.py    # 向量全局检索
        │   │   │   ├── intent_directed.py  # 意图定向检索
        │   │   │   └── keyword_bm25.py     # BM25 关键词检索
        │   │   └── postprocessors/   # 后置处理器实现
        │   │       ├── __init__.py
        │   │       ├── dedup.py            # 去重
        │   │       └── rerank.py           # Rerank 重排序
        │   │
        │   ├── memory/               # 会话记忆管理
        │   │   ├── __init__.py
        │   │   ├── base.py           # ConversationMemory 协议类
        │   │   ├── sliding_window.py # 滑动窗口 + 摘要压缩
        │   │   └── summary.py        # LLM 摘要生成
        │   │
        │   ├── prompt/               # Prompt 模板管理
        │   │   ├── __init__.py
        │   │   ├── loader.py         # 模板加载与渲染 (Jinja2)
        │   │   └── templates/        # .j2 模板文件
        │   │       ├── answer_chat_kb.j2
        │   │       ├── answer_chat_mcp.j2
        │   │       ├── intent_classifier.j2
        │   │       ├── question_rewrite.j2
        │   │       ├── conversation_summary.j2
        │   │       └── guidance_prompt.j2
        │   │
        │   └── mcp/                  # MCP 工具集成
        │       ├── __init__.py
        │       ├── base.py           # MCPToolExecutor 协议类
        │       ├── registry.py       # 工具注册表
        │       └── client.py         # MCP Server 客户端 (HTTP/SSE)
        │
        ├── infra/                    # ===== 基础设施层 =====
        │   ├── __init__.py
        │   │
        │   ├── llm/                  # LLM 模型调用
        │   │   ├── __init__.py
        │   │   ├── base.py           # ChatClient 协议类
        │   │   ├── openai_style.py   # OpenAI 兼容客户端
        │   │   ├── routing.py        # 模型路由 + 三态熔断器
        │   │   ├── circuit_breaker.py# 熔断器实现
        │   │   ├── health.py         # 模型健康状态管理
        │   │   └── probe.py          # 首包探测缓冲
        │   │
        │   ├── embedding/            # Embedding 服务
        │   │   ├── __init__.py
        │   │   ├── base.py           # EmbeddingService 协议类
        │   │   ├── routing.py        # 多供应商 Embedding 路由
        │   │   └── clients/
        │   │       ├── __init__.py
        │   │       ├── siliconflow.py
        │   │       └── ollama.py
        │   │
        │   ├── rerank/               # Rerank 服务
        │   │   ├── __init__.py
        │   │   ├── base.py           # RerankService 协议类
        │   │   └── bailian.py        # 百炼 Rerank
        │   │
        │   ├── vector/               # 向量数据库
        │   │   ├── __init__.py
        │   │   ├── base.py           # VectorStore 协议类
        │   │   ├── milvus.py         # Milvus 实现
        │   │   └── pgvector.py       # PgVector 实现
        │   │
        │   ├── storage/              # 对象存储
        │   │   ├── __init__.py
        │   │   ├── base.py           # FileStorage 协议类
        │   │   └── s3.py             # S3 兼容存储 (MinIO)
        │   │
        │   ├── mq/                   # 消息队列
        │   │   ├── __init__.py
        │   │   ├── base.py           # MessageQueueProducer 协议类
        │   │   └── celery_producer.py# Celery 实现
        │   │
        │   └── cache/                # 缓存
        │       ├── __init__.py
        │       ├── base.py           # CacheService 协议类
        │       └── redis.py          # Redis 实现
        │
        ├── ingestion/                # ===== 文档入库流水线 =====
        │   ├── __init__.py
        │   ├── base.py               # IngestionNode 协议类
        │   ├── pipeline.py           # Pipeline 编排引擎
        │   ├── nodes/                # Pipeline 节点实现
        │   │   ├── __init__.py
        │   │   ├── fetcher.py        # 文档抓取(S3/HTTP/本地)
        │   │   ├── parser.py         # 文档解析(Unstructured)
        │   │   ├── chunker.py        # 分块策略(固定大小/结构感知)
        │   │   ├── enricher.py       # 元数据增强
        │   │   ├── enhancer.py       # 内容增强 (LLM 标题/摘要)
        │   │   └── indexer.py        # 向量化写入
        │   └── schedule/             # 定时刷新调度
        │       ├── __init__.py
        │       └── scheduler.py
        │
        ├── orchestrator/             # ===== RAG 对话编排 =====
        │   ├── __init__.py
        │   ├── chat.py               # RAGChatOrchestrator 主编排
        │   ├── sse.py                # SSE 流式输出
        │   ├── rate_limit.py         # 队列式限流 (Redis ZSET + Lua)
        │   └── trace.py              # 全链路追踪
        │
        ├── api/                      # ===== API 层 =====
        │   ├── __init__.py
        │   ├── deps.py               # 依赖注入
        │   ├── router.py             # 路由注册
        │   ├── chat.py               # 对话接口
        │   ├── knowledge.py          # 知识库管理接口
        │   ├── ingestion.py          # 入库管理接口
        │   ├── intent.py             # 意图树管理接口
        │   ├── trace.py              # 链路追踪接口
        │   ├── admin.py              # 管理后台接口
        │   └── auth.py               # 认证鉴权接口
        │
        ├── models/                   # ===== 数据模型层 =====
        │   ├── __init__.py
        │   ├── user.py
        │   ├── conversation.py
        │   ├── knowledge.py
        │   ├── intent.py
        │   ├── ingestion.py
        │   └── trace.py
        │
        ├── schemas/                  # ===== 请求/响应 Schema =====
        │   ├── __init__.py
        │   ├── chat.py
        │   ├── knowledge.py
        │   ├── ingestion.py
        │   ├── intent.py
        │   ├── trace.py
        │   └── common.py
        │
        ├── config/                   # ===== 配置层 =====
        │   ├── __init__.py
        │   ├── settings.py           # Pydantic Settings
        │   ├── database.py           # SQLAlchemy 引擎/会话
        │   └── logging.py            # 日志配置
        │
        └── common/                   # ===== 通用工具 =====
            ├── __init__.py
            ├── errors.py             # 异常体系 + 错误码
            ├── response.py           # 统一响应体
            ├── context.py            # 用户上下文 / Trace 上下文
            ├── idgen.py              # Snowflake ID 生成
            ├── token_count.py        # Token 计数
            └── thread_pool.py        # CPU 密集型任务线程池
```

---

## 三、架构分层设计

### 3.1 分层职责

| 层级 | 目录 | 职责 | 依赖方向 |
|------|------|------|----------|
| **API 层** | `api/` | HTTP 路由、请求验证、响应序列化 | 依赖 orchestrator、core |
| **编排层** | `orchestrator/` | 业务流程串联、限流、SSE、追踪 | 依赖 core、infra |
| **核心领域层** | `core/` | 重写、意图、检索、记忆、MCP | 依赖 infra |
| **基础设施层** | `infra/` | LLM、Embedding、向量库、缓存、存储 | 无外部依赖 |
| **通用工具层** | `common/` | 异常、响应体、上下文、ID 生成 | 无依赖 |

### 3.2 架构分层对照（Java → Python）

| 原项目 Java 层 | Python 对应 | 说明 |
|----------------|-------------|------|
| `framework` | `common/` + `config/` | 异常体系、统一响应、ID 生成、上下文透传 |
| `infra-ai` | `infra/` | LLM/Embedding/Rerank/向量库/存储/MQ 路由与容错 |
| `bootstrap` (rag/knowledge/ingestion) | `core/` + `orchestrator/` + `ingestion/` | 核心业务逻辑 |
| `bootstrap` (controller) | `api/` | FastAPI 路由 |
| `bootstrap` (dao/entity) | `models/` | SQLAlchemy ORM 模型 |
| `bootstrap` (controller/vo/request) | `schemas/` | Pydantic 请求/响应模型 |

---

## 四、核心模块设计

### 4.1 数据流主链路

```
用户提问
  → 限流检查 (Redis ZSET 队列式限流)
  → 记忆加载 (sliding_window + summary) ← Redis 缓存
  → 问题重写与拆分 (llm_rewriter + multi_split)
  → 意图解析 (tree_resolver)
  → 歧义引导 (guidance) ──→ 置信度不足时返回引导提示
  → 多路检索 (MultiChannelRetrievalEngine)
      ├─ intent_directed (意图定向)
      ├─ vector_global   (全局兜底)
      └─ keyword_bm25    (关键词补充)
  → 后处理链 (dedup → rerank)
  → MCP 工具调用 (如意图非 KB)
  → Prompt 组装 (Jinja2 模板)
  → 流式生成 (SSE + 模型路由容错)
  → 记忆持久化 + Trace 记录
```

### 4.2 多路检索引擎 (`core/retrieve/`)

**设计模式**：策略模式 + 责任链模式

```python
# core/retrieve/base.py
from typing import Protocol, List, runtime_checkable

@runtime_checkable
class SearchChannel(Protocol):
    """检索通道协议 - 实现此协议的类自动可被引擎调度"""
    name: str

    def is_enabled(self, context: "SearchContext") -> bool: ...
    async def search(self, context: "SearchContext") -> "SearchChannelResult": ...

@runtime_checkable
class SearchResultPostProcessor(Protocol):
    """检索后置处理器协议"""
    name: str
    order: int

    async def process(
        self, results: List["RetrievedChunk"], context: "SearchContext"
    ) -> List["RetrievedChunk"]: ...
```

**检索通道实现**：

| 通道 | 用途 | 触发条件 |
|------|------|----------|
| IntentDirectedSearchChannel | 意图定向检索 | 始终启用 |
| VectorGlobalSearchChannel | 全局向量兜底 | 意图置信度 < 0.6 时启用 |
| KeywordBM25SearchChannel | BM25 关键词检索 | 包含专有名词时启用 |

**后处理链**：

| 处理器 | 顺序 | 功能 |
|--------|------|------|
| DeduplicationPostProcessor | 1 | simhash 去重（海明距离 < 3） |
| RerankPostProcessor | 2 | cross-encoder 重排序 |

### 4.3 模型路由与容错 (`infra/llm/`)

**三态熔断器**：CLOSED → OPEN → HALF_OPEN → CLOSED

```python
# infra/llm/circuit_breaker.py
class CircuitBreaker:
    """三态熔断器"""
    
    def __init__(self, failure_threshold: int = 2, open_duration_ms: int = 30000):
        self.failure_threshold = failure_threshold
        self.open_duration_ms = open_duration_ms
        self.state = State.CLOSED
        self.consecutive_failures = 0
        self.open_until = 0
        self.half_open_in_flight = False
    
    def allow_call(self) -> bool:
        if self.state == State.OPEN:
            if time.time() * 1000 < self.open_until:
                return False
            self.state = State.HALF_OPEN
            self.half_open_in_flight = True
            return True
        if self.state == State.HALF_OPEN:
            if self.half_open_in_flight:
                return False
            self.half_open_in_flight = True
            return True
        return True
    
    def mark_success(self):
        self.state = State.CLOSED
        self.consecutive_failures = 0
        self.half_open_in_flight = False
    
    def mark_failure(self):
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.state = State.OPEN
            self.open_until = time.time() * 1000 + self.open_duration_ms
```

**模型路由机制**：

| 机制 | 说明 |
|------|------|
| 优先级降级链 | 按 priority 排序候选模型，失败自动切换 |
| 首包探测 | 缓冲首个 token 前的所有事件，确保切换时无脏数据 |
| 重试机制 | 指数退避 (1s → 2s → 4s)，最大 3 次 |
| 健康检查 | 异步探活线程，定期检测模型可用性 |

### 4.4 队列式限流 (`orchestrator/rate_limit.py`)

基于 Redis ZSET + Lua 脚本 + SSE 通知的排队式限流：

```python
# orchestrator/rate_limit.py
class ChatQueueLimiter:
    """队列式限流：请求入队等待，而非直接拒绝"""
    
    async def enqueue(self, user_id: str, callback: Callable):
        # 1. 入 ZSET 排队
        score = time.time()
        await redis.zadd("chat:queue", {user_id: score})
        
        # 2. 等待出队（Lua 原子判断）
        while True:
            position = await redis.zrank("chat:queue", user_id)
            if position == 0:
                # 队头，尝试获取信号量
                acquired = await self._acquire_semaphore()
                if acquired:
                    await redis.zrem("chat:queue", user_id)
                    await callback()
                    return
            
            # 3. SSE 推送排队状态
            await self._emit_queue_status(position)
            await asyncio.sleep(0.5)
```

### 4.5 会话记忆管理 (`core/memory/`)

| 策略 | 说明 |
|------|------|
| 滑动窗口 | 保留最近 N 轮对话（默认 4 轮） |
| 摘要压缩 | 超限时调用 LLM 生成摘要，控制 Token 成本 |
| Redis 缓存 | `session:{user_id}:{conversation_id}` TTL 30min |
| TTL 过期 | 支持会话级缓存过期 |

### 4.6 文档入库流水线 (`ingestion/`)

**Pipeline 编排**：节点串联执行，支持条件分支

| 节点 | 功能 | 技术 |
|------|------|------|
| Fetcher | 文档抓取 | S3 / HTTP / 本地 |
| Parser | 文档解析 | Unstructured (PDF/Word/HTML) |
| Chunker | 分块策略 | 固定大小 + 结构感知 |
| Enricher | 元数据增强 | 添加来源、时间戳等 |
| Enhancer | 内容增强 | LLM 生成标题/摘要 |
| Indexer | 向量化写入 | Milvus / PgVector |

### 4.7 全链路追踪 (`orchestrator/trace/`)

| 机制 | 说明 |
|------|------|
| 装饰器模式 | `@trace_node` 标记追踪节点 |
| Trace 上下文 | `contextvars` 跨协程透传 |
| OpenTelemetry | span 上报 + 本地 trace 表持久化 |
| Prometheus Metrics | 关键路径耗时 histogram |

---

## 五、错误码体系

| 错误码前缀 | 范围 | 说明 |
|-----------|------|------|
| `RAG_1xxx` | 检索相关 | 如 `RAG_1001` 检索通道不可用 |
| `RAG_2xxx` | LLM 调用 | 如 `RAG_2001` 模型熔断中 |
| `RAG_3xxx` | 知识库/入库 | 如 `RAG_3001` 文档解析失败 |
| `RAG_4xxx` | 会话/记忆 | 如 `RAG_4001` 会话不存在 |
| `RAG_5xxx` | MCP 工具 | 如 `RAG_5001` 工具执行超时 |
| `RAG_9xxx` | 系统级 | 如 `RAG_9001` 限流触发 |

---

## 六、并发模型设计

| 任务类型 | 并发方式 | 说明 |
|----------|----------|------|
| IO 密集型 | asyncio 协程 | LLM 调用、向量检索、Redis 操作 |
| CPU 密集型 | ThreadPoolExecutor | 文档解析、Embedding 计算 |
| 并行检索 | asyncio.gather | 多通道并行执行 |
| 上下文透传 | contextvars | Trace ID、用户信息跨协程传递 |

---

## 七、数据库表结构

| 表名 | 用途 |
|------|------|
| `t_user` | 系统用户 |
| `t_conversation` | 会话列表 |
| `t_message` | 消息记录 |
| `t_conversation_summary` | 会话摘要 |
| `t_knowledge_base` | 知识库 |
| `t_knowledge_document` | 文档 |
| `t_knowledge_chunk` | 分块 |
| `t_intent_node` | 意图树节点 |
| `t_query_term_mapping` | 查询词映射 |
| `t_ingestion_pipeline` | 入库流水线 |
| `t_ingestion_task` | 入库任务 |
| `t_rag_trace_run` | Trace 运行记录 |
| `t_rag_trace_node` | Trace 节点记录 |

---

## 八、10 天实施计划

### 第 1 天：项目脚手架 + 核心框架

**目标**：可运行的空壳项目

| 任务 | 内容 | 交付物 |
|------|------|--------|
| 项目初始化 | `uv init` + 目录结构 | `pyproject.toml` |
| 依赖安装 | FastAPI + SQLAlchemy + Pydantic + redis-py + httpx | 依赖锁定文件 |
| 配置体系 | Pydantic Settings + `.env` 加载 | `config/settings.py` |
| 日志体系 | structlog + Trace ID 注入 | `config/logging.py` |
| 异常体系 | 错误码前缀规范 + 统一响应体 | `common/errors.py` |
| 数据库迁移 | Alembic + 初始 schema | `alembic/versions/` |
| 线程池封装 | `ThreadPoolExecutor` + `ProcessPoolExecutor` | `common/thread_pool.py` |

**验收标准**：`uv run python -m ragent.main` 能启动，`/health` 返回 200

---

### 第 2 天：基础设施层 - LLM 调用框架

**目标**：多模型路由 + 熔断器 + 重试

| 任务 | 内容 | 交付物 |
|------|------|--------|
| ChatClient 协议 | `Protocol` 定义 `async chat()` / `async stream_chat()` | `infra/llm/base.py` |
| OpenAI 兼容客户端 | 百炼 / SiliconFlow / Ollama | `infra/llm/openai_style.py` |
| 熔断器 | 自实现三态熔断 | `infra/llm/circuit_breaker.py` |
| 重试机制 | 指数退避 + 最大 3 次 | `infra/llm/retry.py` |
| 首包探测 | 双 buffer 切换 | `infra/llm/probe.py` |
| 模型路由 | 优先级降级链 | `infra/llm/routing.py` |

**验收标准**：配置 2 个模型，第 1 个熔断后自动切换到第 2 个

---

### 第 3 天：基础设施层 - Embedding / Rerank / 向量库 / 缓存

**目标**：检索相关基础设施全部就绪

| 任务 | 内容 | 交付物 |
|------|------|--------|
| Embedding 路由 | 多供应商切换 | `infra/embedding/` |
| Rerank 服务 | 百炼 Rerank HTTP 调用 | `infra/rerank/` |
| 向量库协议 | `VectorStore` Protocol | `infra/vector/base.py` |
| Milvus 实现 | `pymilvus` 异步封装 | `infra/vector/milvus.py` |
| PgVector 实现 | `pgvector` + SQLAlchemy | `infra/vector/pgvector.py` |
| 缓存分层 | Session / LLM 响应 / 意图树 | `infra/cache/redis.py` |

**验收标准**：向量写入 + 检索端到端通过

---

### 第 4 天：核心层 - 多路检索引擎

**目标**：可插拔的检索通道 + 后处理链

| 任务 | 内容 | 交付物 |
|------|------|--------|
| SearchChannel 协议 | 接口定义 + 自动注册 | `core/retrieve/base.py` |
| IntentDirectedSearchChannel | 意图定向检索 | `core/retrieve/channels/intent_directed.py` |
| VectorGlobalSearchChannel | 全局向量兜底 | `core/retrieve/channels/vector_global.py` |
| KeywordBM25SearchChannel | BM25 关键词检索 | `core/retrieve/channels/keyword_bm25.py` |
| Dedup PostProcessor | simhash 去重 | `core/retrieve/postprocessors/dedup.py` |
| Rerank PostProcessor | cross-encoder 重排序 | `core/retrieve/postprocessors/rerank.py` |

**验收标准**：3 个通道并行执行，后处理链正确过滤排序

---

### 第 5 天：核心层 - 意图识别 + 会话记忆

**目标**：意图树 + 记忆管理

| 任务 | 内容 | 交付物 |
|------|------|--------|
| IntentClassifier 协议 | 分类接口 | `core/intent/base.py` |
| TreeResolver | 树形分类 + 置信度 | `core/intent/tree_resolver.py` |
| Guidance 模块 | 置信度不足时引导 | `core/intent/guidance.py` |
| SlidingWindow | 滑动窗口记忆 | `core/memory/sliding_window.py` |
| Summary 模块 | LLM 摘要压缩 | `core/memory/summary.py` |

**验收标准**：多轮对话上下文正确加载，意图识别准确率 > 80%

---

### 第 6 天：核心层 - 问题重写 + MCP 工具

**目标**：Query Rewrite + MCP 集成

| 任务 | 内容 | 交付物 |
|------|------|--------|
| QueryRewriter 协议 | 重写接口 | `core/rewrite/base.py` |
| LLM Rewriter | Few-shot Prompt 驱动 | `core/rewrite/llm_rewriter.py` |
| MultiSplit | 复杂问题拆子问题 | `core/rewrite/multi_split.py` |
| TermMapping | 同义词映射表 | `core/rewrite/term_mapping.py` |
| MCP Registry | 工具自动注册 | `core/mcp/registry.py` |
| MCP Executor | HTTP/SSE 协议执行 | `core/mcp/client.py` |

**验收标准**：问题重写效果可测，MCP 工具调用成功

---

### 第 7 天：编排层 + API 层 + 限流

**目标**：完整对话链路可运行

| 任务 | 内容 | 交付物 |
|------|------|--------|
| ChatOrchestrator | 主流程编排 | `orchestrator/chat.py` |
| SSE 流式 | `StreamingResponse` | `orchestrator/sse.py` |
| 队列式限流 | Redis ZSET + Lua + SSE 通知 | `orchestrator/rate_limit.py` |
| Trace 装饰器 | `@trace_node` | `orchestrator/trace.py` |
| Chat API | 对话入口 | `api/chat.py` |
| Knowledge API | 知识库 CRUD | `api/knowledge.py` |

**验收标准**：完整对话链路可运行，限流时排队而非拒绝

---

### 第 8 天：文档入库流水线

**目标**：文档处理全链路

| 任务 | 内容 | 交付物 |
|------|------|--------|
| IngestionNode 协议 | 节点接口 | `ingestion/base.py` |
| Pipeline 编排器 | DAG + 条件分支 | `ingestion/pipeline.py` |
| Fetcher | S3 / HTTP / 本地 | `ingestion/nodes/fetcher.py` |
| Parser | Unstructured 解析 | `ingestion/nodes/parser.py` |
| Chunker | 固定大小 + 结构感知 | `ingestion/nodes/chunker.py` |
| Enhancer | LLM 标题/摘要 | `ingestion/nodes/enhancer.py` |
| Indexer | 向量化写入 | `ingestion/nodes/indexer.py` |
| Celery 集成 | 异步任务 | `ingestion/celery_app.py` |

**验收标准**：上传 PDF -> 解析 -> 分块 -> 入库端到端通过

---

### 第 9 天：监控 + 部署

**目标**：可观测 + 可部署

| 任务 | 内容 | 交付物 |
|------|------|--------|
| Prometheus Metrics | 请求耗时 / 错误率 / 队列长度 | `main.py` 集成 |
| OpenTelemetry | Trace 上报 | `orchestrator/trace.py` |
| 健康检查 | /health /ready /live | `api/health.py` |
| Docker Compose | 本地开发环境 | `deploy/docker-compose.yaml` |
| Dockerfile | 多阶段构建 | `deploy/Dockerfile` |
| 环境变量文档 | `.env.example` 完整注释 | `.env.example` |

**验收标准**：`docker-compose up` 一键启动全部服务

---

### 第 10 天：集成测试 + 调优

**目标**：端到端验证 + 性能基线

| 任务 | 内容 | 交付物 |
|------|------|--------|
| 单元测试 | pytest + fixture | `tests/` |
| 集成测试 | 完整对话链路 | `tests/integration/` |
| 性能测试 | locust 并发压测 | `tests/performance/` |
| Prompt 调优 | 各环节迭代优化 | Prompt 模板更新 |
| 熔断器调参 | 失败阈值 / 恢复超时 | 配置优化 |
| 文档完善 | README + API 文档 | `README.md` |

**验收标准**：完整系统可运行，核心链路无阻塞问题

---

## 九、风险与应对

| 风险 | 概率 | 影响 | 应对 |
|------|------|------|------|
| Milvus 部署复杂 | 中 | 第 3 天阻塞 | 先用 PgVector 兜底，Milvus 并行部署 |
| Unstructured 解析慢 | 高 | 第 8 天阻塞 | 线程池隔离，超时降级为纯文本提取 |
| LLM API 不稳定 | 高 | 全阶段影响 | 多供应商路由 + 本地 Ollama 兜底 |
| Prompt 效果不达预期 | 中 | 第 10 天延期 | 预留 2 天 buffer 在 Prompt 调优 |
| asyncio 调试困难 | 中 | 全阶段影响 | 使用 `aiomonitor` + 结构化日志 |

---

## 十、后续迭代方向

1. **扩展检索通道**：混合检索、图数据库检索
2. **多模态支持**：图片、表格解析与检索
3. **Agent 增强**：ReAct 循环、工具调用链
4. **评估体系**：检索召回率、答案准确率评估
5. **多租户隔离**：知识库权限控制
6. **弹性伸缩**：根据负载自动扩缩容

---

*文档生成时间：2026-04-21*
