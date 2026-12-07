"""Bound memory and CPU use per API instance."""

from contextlib import asynccontextmanager
from time import perf_counter

import anyio
from fastapi import HTTPException


def busy() -> HTTPException:
    return HTTPException(
        503,
        detail={"code": "service_busy", "message": "The checker is busy. Try again shortly."},
        headers={"Retry-After": "3"},
    )


@asynccontextmanager
async def reserve(limiter: anyio.CapacityLimiter):
    try:
        limiter.acquire_nowait()
    except anyio.WouldBlock:
        raise busy() from None
    try:
        yield
    finally:
        limiter.release()


class WorkGate:
    def __init__(self, wait_seconds: float = 2.0):
        self._admitted = anyio.CapacityLimiter(3)
        self._workers = anyio.CapacityLimiter(1)
        self._wait_seconds = wait_seconds

    @asynccontextmanager
    async def slot(self):
        started = perf_counter()
        async with reserve(self._admitted):
            with anyio.move_on_after(self._wait_seconds) as deadline:
                await self._workers.acquire()
            if deadline.cancelled_caught:
                raise busy()
            try:
                yield (perf_counter() - started) * 1000
            finally:
                self._workers.release()
