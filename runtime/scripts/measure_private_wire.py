"""Compare the old JSON round trip with projection validation on fixed fixtures.

From runtime/: uv run python scripts/measure_private_wire.py [--baseline]
No services or model are called. Timings are diagnostic, never test assertions.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from contractor_runtime.contracts.allocation import (
    PrepareAllocationRequest,
    ReleaseAllocationRequest,
)
from contractor_runtime.contracts.codec import decode_private, decode_private_projection
from contractor_runtime.contracts.grpc_wire import codec
from contractor_runtime.contracts.grpc_wire import runtime_pb2 as pb
from contractor_runtime.contracts.planner import PlannerOperationResult
from contractor_runtime.contracts.shared_config import SharedConfig
from contractor_runtime.grpc_server import _decode_request
from contractor_runtime.shared_config import install_shared_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    baseline = parser.parse_args().baseline
    root = Path(__file__).parents[2] / "api/testdata/v1alpha1/valid"
    install_shared_config(
        decode_private(SharedConfig, (root / "shared-config.json").read_bytes()).snapshot()
    )
    release = codec.encode(
        json.loads((root / "release-allocation.json").read_bytes()), pb.ReleaseAllocationRequest()
    )
    spec = json.loads((root / "allocation-spec-tool.json").read_bytes())
    prepare = codec.encode(
        {"apiVersion": "contractor/v1alpha1", "spec": spec}, pb.PrepareAllocationRequest()
    )
    planner = {
        "apiVersion": "contractor/v1alpha1",
        "result": {"text": "x" * 500000},
        "stop": False,
        "escalate": False,
    }

    def lifecycle(message, model):
        if not baseline:
            return _decode_request(message, model)
        if message.ByteSize() > 1024 * 1024:
            raise ValueError("benchmark protobuf too large")
        raw = codec.json_bytes(message)
        if len(raw) > 1024 * 1024:
            raise ValueError("benchmark domain too large")
        return decode_private(model, raw)

    def reply():
        if baseline:
            return decode_private(
                PlannerOperationResult, json.dumps(planner, ensure_ascii=False, allow_nan=False)
            )
        return decode_private_projection(PlannerOperationResult, planner)

    for name, operation in (
        ("release", lambda: lifecycle(release, ReleaseAllocationRequest)),
        ("prepare", lambda: lifecycle(prepare, PrepareAllocationRequest)),
        ("planner-500KB", reply),
    ):
        samples = []
        for _ in range(50):
            start = time.perf_counter_ns()
            operation()
            samples.append(time.perf_counter_ns() - start)
        print(json.dumps({"name": name, "median_ns": statistics.median(samples)}))


if __name__ == "__main__":
    main()
