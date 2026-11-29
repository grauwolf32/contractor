"""Joining work whose lifetime belongs to the calling operation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable

from contractor_runtime.core.diagnostics import event, phase


async def join_owned_task(task: asyncio.Future[object]) -> bool:
    """Wait through repeated caller cancellation, returning whether interrupted.

    Never cancel the child or inspect its outcome. The owner must retrieve that
    outcome and choose error/cancellation precedence. Deadlines belong inside
    the owned operation or to the allocation's fencing owner.
    """

    interrupted = False
    with phase("owned_task_join", owned_task=task):
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                if not interrupted:
                    # The child still owns work. Emit before waiting again, not
                    # after the join, so a stuck settlement remains diagnosable.
                    event("owned_task_join", "cancelled", level=30)
                interrupted = True
    return interrupted


async def join_owned_tasks(*operations: Awaitable[object]) -> None:
    """Join every operation before propagating failure or caller cancellation."""

    group = asyncio.gather(*operations, return_exceptions=True)
    interrupted = await join_owned_task(group)
    results = group.result()
    if interrupted:
        raise asyncio.CancelledError
    for result in results:
        if isinstance(result, BaseException):
            raise result
