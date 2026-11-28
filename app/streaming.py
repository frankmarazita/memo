"""Bridge blocking iterators (model generation) onto the event loop."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass
class _Failed:
    exc: BaseException


_DONE = object()


async def iterate_in_thread(make_iter: Callable[[], Iterator[T]]) -> AsyncIterator[T]:
    """Run a blocking iterator in a worker thread and yield its items.

    The whole iterator lives on one thread, so locks it holds are acquired and
    released on the same thread. If the consumer stops early (disconnect,
    cancellation), the worker stops after the item it's producing and closes
    the iterator. Use with contextlib.aclosing so that happens promptly.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[object] = asyncio.Queue()
    stop = threading.Event()

    def put(item: object) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            stop.set()

    def pump() -> None:
        it: Iterator[T] | None = None
        try:
            it = make_iter()
            for item in it:
                if stop.is_set():
                    break
                put(item)
        except BaseException as exc:
            put(_Failed(exc))
        finally:
            try:
                close = getattr(it, "close", None)
                if close is not None:
                    close()
            finally:
                put(_DONE)

    threading.Thread(target=pump, name="memo-stream", daemon=True).start()
    try:
        while True:
            item = await queue.get()
            if item is _DONE:
                return
            if isinstance(item, _Failed):
                raise item.exc
            yield item  # type: ignore[misc]
    finally:
        stop.set()
