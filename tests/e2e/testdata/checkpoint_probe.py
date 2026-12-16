"""Run the real one-slot CLI with counters at the successful Artifact RPC boundary."""

import json
import sys
from pathlib import Path

from contractor_runtime.artifacts import ArtifactClient
from contractor_runtime.cli import main
from contractor_runtime.worker import checkpoint

target = Path(sys.argv.pop(1))
events = []
assignments = {}
initialize = checkpoint.Conversation.__init__
encode = checkpoint._encode
read = ArtifactClient.read_artifact
write = ArtifactClient.write_artifact


def observe_assignment(self, context, client):
    initialize(self, context, client)
    assignments[context.allocation_id] = context.checkpoint


def observe_encode(*args, **kwargs):
    data, full = encode(*args, **kwargs)
    events.append({"kind": "logical", "size": len(full.model_dump_json(by_alias=True).encode())})
    return data, full


def record(client, kind, ref, size):
    grant = assignments[client.allocation_id]
    mode = grant.mode if grant else "ask"
    if grant and (
        (kind == "read" and grant.artifact != ref)
        or (mode == "capture" and grant.artifact.name != ref.name)
    ):
        raise ValueError("Artifact did not match the allocation")
    events.append({"kind": kind, "size": size, "revision": ref.revision, "mode": mode})


async def observe_read(self, ref, **kwargs):
    response = await read(self, ref, **kwargs)
    if kwargs.get("checkpoint"):
        record(self, "read", ref, len(response.data))
    return response


async def observe_write(self, ref, **kwargs):
    receipt = await write(self, ref, **kwargs)
    if kwargs.get("checkpoint"):
        record(self, "write", receipt.artifact, len(kwargs["data"]))
    return receipt


checkpoint.Conversation.__init__ = observe_assignment
checkpoint._encode = observe_encode
ArtifactClient.read_artifact = observe_read
ArtifactClient.write_artifact = observe_write

try:
    main()
finally:
    target.write_text(json.dumps(events), encoding="utf-8")
