from typing import Protocol, runtime_checkable


@runtime_checkable
class MCPToolExecutor(Protocol):
    async def execute(self, tool_name: str, params: dict) -> dict: ...
