"""Synthetic fixtures only. These scripts never enter live author assignments."""

from __future__ import annotations

import io
import zipfile
from datetime import date, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

from kit.contract import require

from .cycle import Cycle, packet
from .market import Panel
from .project import Project
from .runner import Offline, decode, encode, sha


def sample():
    periods = [
        ("2024-03-18", 40),
        ("2025-01-03", 15),
        ("2025-05-06", 15),
        ("2025-09-04", 15),
        ("2026-01-06", 10),
        ("2026-08-03", 10),
    ]
    days = [
        str(date.fromisoformat(d) + timedelta(days=n))
        for d, size in periods
        for n in range(size)
    ]
    bars = {}
    for i, d in enumerate(days):
        bars[d] = {}
        for j, s in enumerate(("AA", "BB", "CC", "DD")):
            u, v = j // 2, j % 2
            close = 105 if i % 5 == 1 and u == v else 100
            bars[d][s] = {
                "open": 100,
                "high": 106,
                "low": 96,
                "close": close,
                "volume": 1 + u,
                "value_rub": 100 + v,
            }
    return Panel(bars, {})


def files(key):
    contrasts = {
        "V1": "First reading",
        "V2": "Second reading",
        "V3": "Their product",
        "V4": "Duplicate product",
    }
    definition = {
        "V1": "[x,x*2]",
        "V2": "[y,y*2]",
        "V3": "[x,y,x*y]",
        "V4": "[x,y,y*x]",
    }[key]
    source = f"""def features(window,parameters):
    out={{}}
    for symbol,bars in window.items():
        x=2*bars[-1]["volume"]-3
        y=2*bars[-1]["value_rub"]-201
        out[symbol]={definition}
    return out
"""
    test = """import unittest
from features import features

class TestCandidate(unittest.TestCase):
    def test_shape(self):
        w={"Z":[{"volume":1,"value_rub":100}]*26}
        self.assertIn("Z",features(w,{}))
"""
    p = {
        "hypothesis": contrasts[key],
        "mechanism": "Synthetic contrast.",
        "scope": "Fixture",
        "contrast": "Lower error",
        "falsifier": "Higher paired loss",
        "parameters": {},
        "components": {"V1": ["x", "twice x"], "V2": ["y", "twice y"]}.get(
            key, ["x", "y"]
        ),
        "joint": ["Product"] if key in ("V3", "V4") else [],
    }
    return {
        "features.py": source,
        "test_features.py": test,
        "proposal.json": encode(p).decode(),
    }


def decide(first, block):
    # The scripted model branches on the observed fact from its own tool response.
    if block == 1 and first:
        kind, reason = "refine", "Both forecasts missed the first event"
    elif block == 1:
        kind, reason = "recheck", "The first observation contradicts the expected event"
    else:
        kind, reason = "confirm", "Check the contrast on the next block"
    return {
        "actions": [
            {
                "kind": kind,
                "reason": reason,
                "candidate": "V1",
                "row": f"B{block}-V1-1",
                "prediction": "Compare the next errors",
            }
        ]
    }


def fixtures():
    return {
        "files": {k: files(k) for k in ("V1", "V2", "V3")},
        "positive": decide(True, 1),
        "negative": decide(False, 1),
        "confirm": decide(False, 2),
        "review": {
            "support": False,
            "reason": "Only synthetic dates",
            "objection": "No external validity",
            "rows": ["B3-V1-1"],
        },
    }


def run_process(base, project, token, root, counterexample):
    require(
        base.startswith("http://127.0.0.1:") and base.split(":")[-1].isdigit(),
        "test harness only",
    )

    def call(path, method="GET", data=None, headers=None, raw=False, limit=4 << 20):
        h = {
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            **(headers or {}),
        }
        if data is not None and type(data) is not bytes:
            data = encode(data)
        with urlopen(
            Request(base + "/v1/" + path, data, h, method=method), timeout=15
        ) as response:
            result = response.read(limit + 1)
        require(len(result) <= limit, "response size")
        return result if raw else decode(result)

    study = Path(root) / "synthetic"
    operator = Project(call, project, "jump-control", study)

    def submit(role, key, data):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if role == "author":
                allowed = {"assignment.json", "interface.md", "bars.csv", "events.csv"}
                if key == "V3":
                    allowed.update({"parent.py", "parent.json", "evidence.json"})
                require(set(z.namelist()) == allowed, "unexpected author input")
                prefix = z.read("bars.csv")
                require(
                    b"2026-" not in prefix
                    and b"_adj" not in prefix
                    and b"split_factor" not in prefix
                    and (
                        b"2025-" not in prefix
                        if key != "V3"
                        else b"2025-05-" not in prefix
                    ),
                    "premature release",
                )
        return operator(role, key, data)

    panel = sample()
    if counterexample:
        day = panel.days[panel.dates(1)[0] + 1]
        panel.bars[day]["AA"].update(close=104.999)
    result = Cycle(panel, Offline(), submit, study).run()
    if counterexample:
        require(
            result["chosen"] is None
            and result["status"] == "abstained"
            and not result["holdoutOpened"]
            and result["runs"] == 5,
            "unexpected final release",
        )
        return result
    require(
        result["chosen"] == "V3"
        and result["status"] == "stable"
        and not result["claim"]
        and result["runs"] == 6
        and result["versions"] == 3,
        "synthetic cycle",
    )
    return result


class Hand:
    """Fixed numeric answers for offline sequencing tests. No submitted Python is imported."""

    def __init__(self):
        self.calls = 0

    def features(self, candidate, window):
        self.calls += 1
        identity = candidate["proposal"]["hypothesis"]
        rows = {}
        for s, bars in window.items():
            x = 2 * bars[-1]["volume"] - 3
            y = 2 * bars[-1]["value_rub"] - 201
            rows[s] = {"First reading": [x, 2 * x], "Second reading": [y, 2 * y]}.get(
                identity, [x, y, x * y]
            )
        return rows

    def estimate(self, packet):
        self.calls += 1
        require(
            set(packet) == {"train", "labels", "components", "test"}, "future labels"
        )
        rows = packet["test"]
        series = {
            k: [0.5] * len(rows)
            for k in ("frequency", "single1", "single2", "joint", "full")
        }
        if len(rows[0]) == 3:
            series["full"] = [0.9 if r[-1] > 0 else 0.1 for r in rows]
        return series


def scripted(role, key, data):
    if role == "author":
        out = packet(files(key))
    elif role == "review":
        out = encode(fixtures()["review"])
    else:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            block = int(key[-1])
            row = next(
                row
                for row in z.read("facts.csv").decode().splitlines()
                if row.startswith(f"B{block}-V1-1,")
            )
        out = encode(decide(int(row.split(",")[3]), block))
    return {
        "runId": "test-" + key,
        "state": "succeeded",
        "inputDigest": sha(data),
        "outputDigest": sha(out),
        "output": {"revision": "fixture-" + key},
    }, out
