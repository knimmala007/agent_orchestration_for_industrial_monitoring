import asyncio
from typing import Dict

class EventBus:
    def __init__(self):
        self._queue: asyncio.Queue = asyncio.Queue()

    async def put(self, snapshot: Dict) -> None:
        await self._queue.put(snapshot)

    async def get(self) -> Dict:
        return await self._queue.get()

    def size(self) -> int:
        return self._queue.qsize()
