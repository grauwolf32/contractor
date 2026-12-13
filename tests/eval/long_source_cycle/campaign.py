"""Serial research observer entry point, with explicit start and stop boundaries.

The local adapter contains credentials and artifact export plumbing. Its API reads
are bounded; this driver never treats an arbitrary exception as a cancel command.
Native controllers retain work/token/wall bounds when observation is unavailable.
"""

import argparse
import datetime
import fcntl
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from supervisor import Observer, append_observation, terminal_current


def now():
    return datetime.datetime.now(datetime.UTC).isoformat()


def command(adapter, protocol, kind):
    endpoint = "/v1/eval-experiments/" + protocol["experimentId"]
    current = adapter.req(endpoint)
    if terminal_current(current) or (
        kind == "cancel" and current["state"] == "cancelling"
    ):
        return
    if kind == "start" and current["state"] != "ready":
        if current["state"] in ("running", "paused", "pausing", "cancelling"):
            adapter.save("start-reconciled", {"state": current["state"], "at": now()})
            return
        raise RuntimeError("Native start must be reconciled")
    body = {"kind": kind, "planSha256": protocol["planSha256"]}
    key = protocol["series"] + "-" + kind
    intent = {"body": body, "idempotencyKey": key, "revision": current["revision"]}
    path = adapter.OWN / (kind + "-intent.json")
    if path.exists():
        previous = json.loads(path.read_text())
        if previous["body"] != body or previous["idempotencyKey"] != key:
            raise RuntimeError("Existing command intent differs")
    else:
        adapter.save(kind + "-intent", intent | {"at": now()})
    # Ambiguity is reconciled by a native read and this same key on the next
    # iteration, never by creating another member or experiment.
    receipt = adapter.req(
        endpoint + "/commands", body, "POST", key=key, revision=current["revision"]
    )
    adapter.save(kind + "-receipt", {"receipt": receipt, "at": now()})


def tick(observer, adapter, protocol, *, allow_start):
    observation = observer.observe()
    if observation["terminal"]:
        return observation
    if observation["experiment"]["state"] == "ready" and (
        observation["capacity"] != "available" or not adapter.settings_match(protocol)
    ):
        raise RuntimeError("Fresh preflight failed; no native command sent")
    if not adapter.settings_match(protocol):
        observation["stopReason"] = "authoritative model/admission drift"
        command(adapter, protocol, "cancel")
    elif observation["capacity"] in ("exhausted", "gap"):
        observation["stopReason"] = "confirmed receiver " + observation["capacity"]
        command(adapter, protocol, "cancel")
    elif observation["experiment"]["state"] == "ready":
        if not allow_start:
            raise RuntimeError("Fresh dispatch requires explicit --start")
        command(adapter, protocol, "start")
    adapter.delivery(observation)
    return observation


def run(args):
    sys.path.insert(0, str(args.adapter_dir.resolve()))
    adapter = importlib.import_module("observer_adapter")
    protocol = json.loads(args.protocol.read_text())
    committed = subprocess.check_output(
        [
            "git",
            "show",
            args.protocol_commit + ":" + str(args.protocol.relative_to(adapter.WORK)),
        ],
        cwd=adapter.WORK,
    )
    if committed != args.protocol.read_bytes():
        raise RuntimeError("Protocol must be committed exactly before dispatch")
    observer = Observer(
        protocol,
        get=adapter.req,
        page=adapter.page,
        health=adapter.health,
        received_ids=adapter.received_ids,
    )
    # One owner per campaign; process exit releases the OS lock without deleting history.
    with (adapter.OWN / "observer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        adapter.save(
            "observer-process",
            {"pid": os.getpid(), "at": now(), "protocolCommit": args.protocol_commit},
        )
        awake = (
            subprocess.Popen(
                ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if sys.platform == "darwin"
            else None
        )
        deadline = time.monotonic() + protocol["evalBudgets"]["wallMs"] / 1000 + 600
        try:
            while time.monotonic() < deadline:
                sample = {"observedAt": now()}
                try:
                    observation = tick(
                        observer, adapter, protocol, allow_start=args.start
                    )
                    sample.update(
                        progress="known",
                        state=observation["experiment"]["state"],
                        knownRuns=len(observation["runIds"]),
                        remainingPlannedRuns=observation["remainingPlannedRuns"],
                        capacity=observation["capacity"],
                    )
                    adapter.save("last-native-progress", observation)
                    append_observation(adapter.OWN / "observations.json", sample)
                    started = observation["experiment"].get("startedAt")
                    if started:
                        end = datetime.datetime.fromisoformat(
                            started
                        ) + datetime.timedelta(
                            milliseconds=protocol["evalBudgets"]["wallMs"], minutes=10
                        )
                        deadline = min(
                            deadline,
                            time.monotonic()
                            + max(
                                0,
                                (
                                    end - datetime.datetime.now(datetime.UTC)
                                ).total_seconds(),
                            ),
                        )
                    if observation["terminal"]:
                        adapter.collect(observation)
                        adapter.save(
                            "observer-complete",
                            {
                                "at": now(),
                                "state": sample["state"],
                                "knownRuns": sample["knownRuns"],
                            },
                        )
                        return
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                    TypeError,
                ) as error:
                    # No model start/retry/cancel here. Preserve uncertainty and
                    # prior samples; the next read rechecks native authoritative state.
                    sample.update(progress="unknown", errorType=type(error).__name__)
                    adapter.save(
                        "observer-last-error", sample | {"message": str(error)[:1024]}
                    )
                    append_observation(adapter.OWN / "observations.json", sample)
                time.sleep(15)
            raise RuntimeError(
                "Bounded observation horizon expired; native budgets remain authoritative"
            )
        finally:
            if awake is not None:
                awake.terminate()
                awake.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-commit", required=True)
    parser.add_argument("--start", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
