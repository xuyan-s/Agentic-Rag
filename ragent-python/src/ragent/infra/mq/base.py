from typing import Protocol, runtime_checkable


@runtime_checkable
class MessageQueueProducer(Protocol):
    async def produce(self, topic: str, message: dict): ...
