"""Synchronous adapter for a local, serial, offline continuation simulation."""

import hashlib
import json
import math
import os
import select
import subprocess
import time
from pathlib import Path

MAX_LINE = 8 << 20


def canonical(obj):
    # This closed schema only has ASCII field names, exact integral numbers,
    # booleans and strings. Maps with arbitrary keys and floats are not inputs.
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def request(snapshot):
    return {
        "schemaVersion": 1,
        "policyID": "continuation",
        "policyVersion": 1,
        "parameters": {},
        "snapshot": snapshot,
    }


def _require(condition):
    if not condition:
        raise ValueError("invalid strategy response")


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs))
    return result


def _check_reply(raw, sent, snapshot):
    reply = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if reply == {"error": "invalid-input"}:
        raise ValueError("invalid strategy input")
    _require(isinstance(reply, dict) and reply.keys() == {"requestDigest", "decision"})
    _require(reply["requestDigest"] == digest(sent))
    decision = reply["decision"]
    _require(isinstance(decision, dict))
    if decision.get("kind") == "stop":
        _require(decision.keys() == {"kind", "reason"})
        reasons = {"no-new-work", "task-budget-exhausted"}
        if "select" in snapshot:
            reasons.add("material-budget-exhausted")
        _require(decision["reason"] in reasons)
    elif "gate" in snapshot:
        _require(decision == {"kind": "prepare"})
    else:
        _require(decision.keys() == {"kind", "ids", "results", "through"})
        _require(decision["kind"] == "continue" and type(decision["through"]) is int)
        # Verify references against this one visible snapshot. Never calculate
        # capacity, choose a cursor or replace a missing Go answer here.
        selection = snapshot["select"]
        ids, results = decision["ids"], decision["results"]
        _require(
            isinstance(ids, list) and 0 < len(ids) <= 32 and isinstance(results, list)
        )
        new = [r for r in selection["new"] if r["ordinal"] <= decision["through"]]
        _require(new and new[-1]["ordinal"] == decision["through"])
        count = len(ids) - len(new)
        _require(0 <= count <= len(selection["previous"]))
        previous = selection["previous"][-count:] if count else []
        _require([r["taskID"] for r in previous + new] == ids)
        if selection["wantsResults"]:
            available = dict.fromkeys(
                canonical(r["result"]) for r in new + previous[::-1] if "result" in r
            )
            _require(list(map(canonical, results)) == list(available))
        else:
            _require(not previous and not results)
    return decision


class StrategyReplay:
    """One local child per series. Any protocol or transport error ends the series."""

    def __init__(self, binary, timeout=10.0):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid strategy timeout")
        self.binary = Path(binary).resolve()
        self.timeout = timeout
        self._process = None

    def __enter__(self):
        if self._process is not None:
            raise RuntimeError("strategy process already started")
        self._process = subprocess.Popen(
            [self.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
        )
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        child, self._process = self._process, None
        if child is not None:
            with child:
                child.kill()

    def decide(self, snapshot):
        if self._process is None:
            raise RuntimeError("strategy process is closed")
        try:
            sent = canonical(request(snapshot))
            if len(sent) > MAX_LINE:
                raise ValueError("strategy request too large")
            raw = self._exchange(sent + b"\n")
            return _check_reply(raw, sent, snapshot)
        except BaseException:
            self.close()
            raise

    def _exchange(self, line):
        deadline = time.monotonic() + self.timeout
        writer, reader = self._process.stdin, self._process.stdout
        os.set_blocking(writer.fileno(), False)
        pending = memoryview(line)
        response = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("strategy request timed out")
            readable, writable, _ = select.select(
                [reader], [writer] if pending else [], [], remaining
            )
            if readable:
                chunk = os.read(
                    reader.fileno(), min(65536, MAX_LINE + 1 - len(response))
                )
                if not chunk or pending:
                    raise RuntimeError("unexpected strategy stream")
                response.extend(chunk)
                if b"\n" in chunk:
                    _require(response.find(b"\n") == len(response) - 1)
                    return response[:-1]
                _require(len(response) <= MAX_LINE)
            if writable:
                pending = pending[os.write(writer.fileno(), pending) :]
