"""Measure State publication/copy cost with fixture policy and no live services.

From runtime/: uv run python scripts/measure_worker_state.py
Repeat on both revisions with the same locked environment. Timings are diagnostic,
not correctness assertions; the State tests own isolation and byte-limit checks.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from pathlib import Path

from contractor_runtime.contracts.codec import decode_private
from contractor_runtime.contracts.shared_config import SharedConfig
from contractor_runtime.shared_config import install_shared_config
from contractor_runtime.telemetry.metrics import MetricsState
from contractor_runtime.worker.state import WorkerStateStore


async def measure(records: int) -> None:
    metrics = MetricsState()
    for _ in range(records):
        metrics.record_tool_call(
            "read_file", arguments={"path": "a" * 3000}, result={}, duration_ms=1
        )
    state = WorkerStateStore(metrics)
    sync_samples, copy_samples = [], []
    for _ in range(50):
        start = time.perf_counter_ns()
        await state.sync_metrics()
        sync_samples.append(time.perf_counter_ns() - start)
        start = time.perf_counter_ns()
        await state.snapshot()
        copy_samples.append(time.perf_counter_ns() - start)
    print(
        json.dumps(
            {
                "records": records,
                "state_bytes": len(
                    json.dumps(await state.snapshot(), separators=(",", ":")).encode()
                ),
                "sync_median_ns": statistics.median(sync_samples),
                "copy_median_ns": statistics.median(copy_samples),
            }
        )
    )


async def main() -> None:
    fixture = Path(__file__).parents[1] / "tests/testdata/shared-config.json"
    install_shared_config(decode_private(SharedConfig, fixture.read_bytes()).snapshot())
    for records in (0, 100, 1000):
        await measure(records)


if __name__ == "__main__":
    asyncio.run(main())
