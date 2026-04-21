from typing import Protocol, runtime_checkable


@runtime_checkable
class QueryRewriter(Protocol):
    async def rewrite(self, query: str, context: dict) -> list[str]: ...
