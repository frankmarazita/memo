import asyncio
import threading
from contextlib import aclosing

import pytest

from app.streaming import iterate_in_thread


def test_early_exit_closes_iterator_and_releases_lock():
    lock = threading.Lock()
    closed = threading.Event()

    def gen():
        with lock:
            try:
                for i in range(1000):
                    yield i
            finally:
                closed.set()

    async def run():
        async with aclosing(iterate_in_thread(gen)) as items:
            async for item in items:
                assert item == 0
                break

    asyncio.run(run())
    assert closed.wait(2)
    assert lock.acquire(timeout=2)


def test_errors_propagate_to_consumer():
    def gen():
        yield 1
        raise ValueError("boom")

    async def run():
        return [i async for i in iterate_in_thread(gen)]

    with pytest.raises(ValueError, match="boom"):
        asyncio.run(run())
