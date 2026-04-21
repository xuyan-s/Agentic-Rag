from typing import Protocol, runtime_checkable


@runtime_checkable
class QueryRewriter(Protocol):
    async def rewrite(self, query: str, context: dict) -> list[str]: ...


@runtime_checkable
class IntentClassifier(Protocol):
    async def classify(self, query: str, context: dict) -> dict: ...


@runtime_checkable
class SearchChannel(Protocol):
    name: str
    def is_enabled(self, context: dict) -> bool: ...
    async def search(self, context: dict) -> list: ...


@runtime_checkable
class SearchResultPostProcessor(Protocol):
    name: str
    order: int
    async def process(self, results: list, context: dict) -> list: ...


@runtime_checkable
class ConversationMemory(Protocol):
    async def load(self, user_id: str, conversation_id: str) -> list: ...
    async def save(self, user_id: str, conversation_id: str, messages: list): ...


@runtime_checkable
class ChatClient(Protocol):
    async def chat(self, messages: list, **kwargs) -> str: ...
    async def chat_stream(self, messages: list, **kwargs): ...


@runtime_checkable
class EmbeddingService(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class RerankService(Protocol):
    async def rerank(self, query: str, documents: list) -> list: ...


@runtime_checkable
class VectorStore(Protocol):
    async def search(self, vector: list[float], top_k: int, **kwargs) -> list: ...
    async def upsert(self, vectors: list[list[float]], metadata: list[dict]): ...
    async def delete(self, ids: list[str]): ...


@runtime_checkable
class FileStorage(Protocol):
    async def upload(self, file_path: str, object_name: str) -> str: ...
    async def download(self, object_name: str, file_path: str): ...
    async def delete(self, object_name: str): ...


@runtime_checkable
class MessageQueueProducer(Protocol):
    async def produce(self, topic: str, message: dict): ...


@runtime_checkable
class CacheService(Protocol):
    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, ttl: int | None = None): ...
    async def delete(self, key: str): ...


@runtime_checkable
class IngestionNode(Protocol):
    name: str
    async def execute(self, context: dict) -> dict: ...


@runtime_checkable
class MCPToolExecutor(Protocol):
    async def execute(self, tool_name: str, params: dict) -> dict: ...
