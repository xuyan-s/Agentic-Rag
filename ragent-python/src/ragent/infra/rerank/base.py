from typing import Protocol, runtime_checkable


@runtime_checkable
class RerankService(Protocol):
    async def rerank(self, query: str, documents: list) -> list: ...
