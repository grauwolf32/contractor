"""Measure request encoding for split and hypothetical combined Planner turns.

From runtime/: uv run python scripts/measure_planner_turn.py
The proposal is never dispatched to Server. This compares encoding cost and
packet sizes only; the real routing fixture measures current native RPC cost.
"""

import json
import statistics
import time

from contractor_runtime.contracts.grpc_wire import codec
from contractor_runtime.contracts.grpc_wire import runtime_pb2 as pb
from contractor_runtime.contracts.planner import PlannerOperation

before = {"retainedBytes": 0}
after = {"inputTokens": 7, "outputTokens": 3, "cachedTokens": 0, "calls": ["finish"]}
finish = {"outcome": "succeeded", "summary": "Done", "artifacts": {}}
result = {
    "method": (
        "Encoding-only comparison with a non-dispatched combined-turn proposal. "
        "No Server semantics or production speedup inferred."
    ),
    "cases": [],
}
for count in [1, 100, 1000]:
    for variant in ["split", "combined"]:
        ops = [("before_model", before)] + (
            [("after_model", after), ("finish", finish)]
            if variant == "split"
            else [
                (
                    "complete_model_turn",
                    {"usage": after, "tool": {"name": "finish", "arguments": finish}},
                )
            ]
        )
        samples = []
        for _ in range(5):
            start = time.perf_counter_ns()
            json_bytes = proto_bytes = 0
            for turn in range(count):
                for index, (name, args) in enumerate(ops):
                    value = PlannerOperation(
                        apiVersion="contractor/v1alpha1",
                        sequence=turn * len(ops) + index + 1,
                        name=name,
                        arguments=args,
                    ).model_dump(mode="json", by_alias=True)
                    json_bytes += len(
                        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
                    )
                    proto_bytes += codec.encode(value, pb.PlannerOperationRequest()).ByteSize()
            samples.append(time.perf_counter_ns() - start)
        result["cases"].append(
            {
                "turns": count,
                "variant": variant,
                "requests": count * len(ops),
                "json_bytes": json_bytes,
                "protobuf_bytes": proto_bytes,
                "encode_median_ns": statistics.median(samples),
            }
        )
print(json.dumps(result, indent=2))
