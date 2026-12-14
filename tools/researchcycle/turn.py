"""Measure one permitted F01 input from a prepared, exact Server archive.

This consumer never opens ZIPs, executes model code, selects a question or
accepts a hypothesis. The only subject is the trusted, pinned text transform.
"""

from __future__ import annotations

import sys
from pathlib import Path

from documents import (
    STRATEGIES,
    bounded,
    decode,
    encoded_proposal,
    exact,
    fields,
    proposal,
    store_once,
)
from experiment import canonical, digest
from field import breaks, inputs


def advance(proposal_raw, decision_raw, subject):
    doc, rank = proposal(proposal_raw)
    decision = decode(decision_raw)
    if type(decision) is not dict:
        raise ValueError("decision object")
    fields(
        decision,
        "schema strategy kind reason rank"
        + (" choice" if decision.get("kind") == "observe" else ""),
    )
    if type(decision["rank"]) is not list or type(decision["strategy"]) is not str:
        raise ValueError("decision rank or strategy")
    for row in decision["rank"]:
        fields(row, "id disagreements")
        if type(row["id"]) is not str or type(row["disagreements"]) is not int:
            raise ValueError("decision rank member")
    if (
        decision["schema"] != "contractor.research.decision.v1"
        or decision["strategy"] not in STRATEGIES
        or decision["rank"] != rank
    ):
        raise ValueError("decision does not match the proposal")
    # Validate the entire finite menu before invoking the trusted measurement.
    for row in doc["observations"] + doc["checks"]:
        inputs(row["id"])
    useful = [r for r in doc["checks"] if len(set(r["predictions"])) > 1]
    if decision["kind"] == "stop":
        expected = "no_discriminator" if doc["checks"] else "exhausted"
        if useful or decision["reason"] != expected:
            raise ValueError("invalid stop")
        return proposal_raw, {"kind": "stop", "reason": expected}
    if decision["kind"] != "observe" or decision["reason"] not in {
        "verify_top_two",
        "separate_contenders",
        "challenge_leader",
    }:
        raise ValueError("invalid observation decision")
    selected = next((r for r in useful if r["id"] == decision["choice"]), None)
    if selected is None or len(doc["observations"]) >= 8:
        raise ValueError("unavailable observation")
    # Check output capacity before measuring, using the largest legal value.
    doc["checks"] = [r for r in doc["checks"] if r["id"] != selected["id"]]
    row = dict(selected, observed=1000000)
    doc["observations"].append(row)
    encoded_proposal(doc)
    output = subject(*inputs(selected["id"]))
    if type(output) is not str or len(output.encode()) > 1024:
        raise ValueError("text measurement bound")
    row["observed"] = breaks(output)
    return encoded_proposal(doc), dict(row, kind="observe", output=output)


def execute(root, turn, subject):
    if turn not in (1, 2):
        raise ValueError("two explicit turns only")
    manifest = decode(bounded(root / "handoff/manifest.json"))
    fields(manifest, "schema runId entries")
    if (
        manifest["schema"] != "contractor.artifact-manifest.v1"
        or type(manifest["runId"]) is not str
        or not manifest["runId"]
    ):
        raise ValueError("archive manifest")
    fields(manifest["entries"], "proposals decision")
    raws = {}
    for slot, namespace, name in (
        ("proposals", "producer" if turn == 1 else "measure1", "proposals"),
        ("decision", f"select{turn}", "decision"),
    ):
        raw = bounded(root / "handoff/artifacts" / slot)
        pin = manifest["entries"][slot]
        exact(raw, pin)
        if pin["ref"]["namespace"] != namespace or pin["ref"]["name"] != name:
            raise ValueError("changed handoff binding")
        raws[slot] = raw
    next_raw, observation = advance(raws["proposals"], raws["decision"], subject)
    receipt = canonical(
        {
            "schema": "research.text.turn.v1",
            "turn": turn,
            "inputs": manifest,
            "measurement": observation,
            "outputDigest": "sha256:" + digest(next_raw),
        }
    )
    # Pure bounded text transformations can be recomputed after a local crash.
    # Ordinary Artifact publication owns the durable receipt and claim fencing.
    store_once(root / "proposals.json", next_raw)
    store_once(root / "measurement.json", receipt)
    return observation


if __name__ == "__main__":
    from subject import measure

    try:
        if len(sys.argv) != 2 or sys.argv[1] not in ("1", "2"):
            raise ValueError("use turn.py 1 or 2")
        execute(Path.cwd(), int(sys.argv[1]), measure)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
    print("READY")
