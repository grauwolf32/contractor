"""Inject a single missing Prepare reply between real Runtime and Server processes."""

import asyncio
import sys
from pathlib import Path

from contractor_runtime.allocation.errors import AllocationError
from contractor_runtime.allocation.service import AllocationService
from contractor_runtime.cli import main

root = Path(sys.argv.pop(1))
prepare = AllocationService.prepare


async def prepare_with_barrier(self, spec):
    result = await prepare(self, spec)
    if not root.is_dir():
        return result
    if spec.logical_agent_name == "builder":
        (root / "worker").touch()
        return result
    if spec.logical_agent_name != "planner_executor":
        raise RuntimeError("unexpected participant at Streamline barrier")
    (root / "executor").touch()
    async with asyncio.timeout(15):
        while not (root / "reject").exists():
            await asyncio.sleep(0.01)
    raise AllocationError(
        "allocation_conflict", "scripted prepare rejection", retryable=False, status_code=409
    )


AllocationService.prepare = prepare_with_barrier
main()
