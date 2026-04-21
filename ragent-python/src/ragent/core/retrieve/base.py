from typing import Protocol, List, runtime_checkable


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
