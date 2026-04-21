from typing import Protocol, runtime_checkable


@runtime_checkable
class IngestionNode(Protocol):
    name: str
    async def execute(self, context: dict) -> dict: ...
