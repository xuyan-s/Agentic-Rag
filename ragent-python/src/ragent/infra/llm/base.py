from typing import Protocol, runtime_checkable


@runtime_checkable
class ChatClient(Protocol):
    async def chat(self, messages: list, **kwargs) -> str: ...
    async def chat_stream(self, messages: list, **kwargs): ...
