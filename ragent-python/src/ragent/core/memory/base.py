from typing import Protocol, runtime_checkable


@runtime_checkable
class ConversationMemory(Protocol):
    async def load(self, user_id: str, conversation_id: str) -> list: ...
    async def save(self, user_id: str, conversation_id: str, messages: list): ...
