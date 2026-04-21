from typing import Protocol, runtime_checkable


@runtime_checkable
class IntentClassifier(Protocol):
    async def classify(self, query: str, context: dict) -> dict: ...
