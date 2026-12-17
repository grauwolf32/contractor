"""An ordinary Project Run supplies a hypothesis or a judgement, never a score."""

from __future__ import annotations

import csv
import io
import os
import time
import zipfile
from pathlib import Path

from kit.contract import require

from .runner import accept, decode, encode, sha
from .score import Evaluator, select

HERE = Path(__file__).parent


def packet(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, content in sorted(files.items()):
            data = content.encode() if type(content) is str else encode(content)
            require(len(data) <= 2 << 20, "input file bound")
            z.writestr(zipfile.ZipInfo(name), data)
    require(out.tell() <= 4 << 20, "input packet bound")
    return out.getvalue()


def store(file, raw):
    """The first recorded response is authoritative, including a failure."""
    require(len(raw) <= 4 << 20, "ledger entry bound")
    if file.exists():
        require(file.read_bytes() == raw, "ledger conflict")
        return
    with file.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def note(obj, k):
    require(
        type(obj[k]) is str and obj[k].strip() and len(obj[k]) <= 2048,
        "empty or oversized judgement",
    )


def check_actions(answer, rows, slots):
    require(type(answer) is dict and set(answer) == {"actions"}, "action record")
    actions = answer["actions"]
    require(type(actions) is list and 1 <= len(actions) <= 2, "decision budget")
    for a in actions:
        require(
            type(a) is dict
            and set(a) == {"candidate", "row", "reason", "kind", "prediction"},
            "decision shape",
        )
        require(
            a["kind"] in ("explore", "refine", "recheck", "confirm")
            and a["row"] in rows
            and a["candidate"] == rows[a["row"]]["candidate"],
            "unassigned evidence",
        )
        note(a, "reason")
        note(a, "prediction")
        slots -= int(a["kind"] in ("explore", "refine"))
    require(slots >= 0, "version budget")
    return actions


def check_review(answer, keys):
    require(
        type(answer) is dict
        and set(answer) == {"support", "reason", "objection", "rows"}
        and type(answer["support"]) is bool,
        "review shape",
    )
    for field in ("reason", "objection"):
        note(answer, field)
    rows = answer["rows"]
    require(
        type(rows) is list
        and 1 <= len(rows) <= 3
        and len(set(rows)) == len(rows)
        and all(k in keys for k in rows),
        "review references",
    )


def compact(scores):
    return {
        k: {f: v for f, v in s.items() if f not in ("byDate", "halves")}
        for k, s in scores.items()
    }


class Cycle:
    def __init__(self, panel, computer, submit, root):
        self.panel = panel
        self.submit = submit
        self.root = root
        self.ev = Evaluator(panel, computer, self.save)
        self.pool = {}
        self.receipts = {}
        self.turns = []
        self.rows = {}
        self.end = time.monotonic() + 14400

    def save(self, key, data):
        store(self.root / (key + ".json"), encode(data))

    def call(self, role, key, files):
        require(
            key not in self.receipts
            and len(self.receipts) < (10 if role == "review" else 9)
            and time.monotonic() < self.end,
            "Run budget",
        )
        data = packet(files)
        self.save(
            key + "-request", {"role": role, "sha256": sha(data), "bytes": len(data)}
        )
        receipt, output = self.submit(role, key, data)
        require(
            receipt["state"] == "succeeded"
            and receipt["inputDigest"] == sha(data)
            and receipt["outputDigest"] == sha(output)
            and receipt["output"]["revision"]
            and receipt["runId"] not in {r["runId"] for r in self.receipts.values()},
            "unbound Run result",
        )
        self.save(key + "-receipt", receipt)
        self.receipts[key] = receipt
        store(self.root / (key + ".bin"), output)
        return output

    def propose(self, block, action=None):
        require(len(self.pool) < 6 and block in (1, 2, 3), "too many versions")
        name = "V" + str(len(self.pool) + 1)
        parent = action["candidate"] if action and action["kind"] == "refine" else None
        assignment = {
            "candidate": name,
            "parent": parent,
            "action": action,
            "block": block,
        }
        files = self.panel.visible(block)
        files["assignment.json"] = assignment
        files["interface.md"] = (HERE / "interface.md").read_text()
        if action:
            files["evidence.json"] = self.rows[action["row"]]
        if parent:
            files["parent.py"] = self.pool[parent]["source"]
            files["parent.json"] = self.pool[parent]["proposal"]
        raw = self.call("author", name, files)
        v = accept(raw)
        v.update(
            parent=parent, author=self.receipts[name]["runId"], registeredBefore=block
        )
        self.pool[name] = v
        self.save(name + "-registered", {k: v[k] for k in v if k != "source"})

    def measure(self, block, pool):
        forecasts, obs = self.ev.measure(block, pool)
        turn = {
            "block": block,
            "forecastDigest": obs["forecastDigest"],
            "scores": compact(obs["scores"]),
        }
        self.turns.append(turn)
        for name, rows in obs["rows"].items():
            for n, row in enumerate(rows):
                key = f"B{block}-{name}-{n + 1}"
                self.rows[key] = dict(row, candidate=name, block=block)
        return forecasts, obs["scores"]

    def evidence(self, assignment):
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "row",
                "day",
                "symbol",
                "observed",
                "frequency",
                "full",
                "joint",
                "single1",
                "single2",
                "single3",
                "single4",
            ]
        )
        for k, r in self.rows.items():
            p = r["p"]
            writer.writerow(
                [
                    k,
                    r["day"],
                    r["symbol"],
                    r["y"],
                    p["frequency"],
                    p["full"],
                    p["joint"],
                    *(p.get(f"single{i}") for i in range(1, 5)),
                ]
            )
        summary = {
            "turns": self.turns,
            "receipts": self.receipts,
            "versions": {
                k: {f: v for f, v in c.items() if f != "source"}
                for k, c in self.pool.items()
            },
        }
        return {
            "assignment.json": assignment,
            "summary.json": summary,
            "facts.csv": stream.getvalue(),
        }

    def feedback(self, block):
        slots = 6 - len(self.pool)
        key = f"decision-{block}"
        assignment = {
            "block": block,
            "availableVersions": slots,
            "availableRuns": 9 - len(self.receipts),
            "latestPrefix": f"B{block}-",
        }
        answer = decode(self.call("analyst", key, self.evidence(assignment)))
        latest = {k: r for k, r in self.rows.items() if r["block"] == block}
        actions = check_actions(answer, latest, slots)
        self.turns[-1]["actions"] = actions
        self.save(key + "-accepted", dict(assignment, actions=actions))
        for action in actions:
            if action["kind"] in ("refine", "explore"):
                self.propose(block + 1, action)
            elif action["kind"] == "recheck":
                r = latest[action["row"]]
                i = self.panel.days.index(r["day"])
                require(self.panel.outcome(i, r["symbol"]) == r["y"], "fact mismatch")
                expected = self.ev.cache[action["candidate"]][i]
                actual = self.ev.computer.features(
                    self.pool[action["candidate"]], self.panel.window(i)
                )
                require(expected == actual, "feature mismatch")
                self.turns[-1].setdefault("rechecked", []).append(action["row"])

    def run(self):
        # A journal is single-use. A lost HTTP response is reconciled within
        # its existing Run operation. Never reopen the final block on restart.
        self.root.mkdir(mode=0o700, parents=False, exist_ok=False)
        try:
            self.propose(1)
            self.propose(1)
            for block in (1, 2):
                self.measure(block, self.pool)
                self.feedback(block)
            forecasts, scores = self.measure(3, self.pool)
            chosen = select(scores, self.pool)
            self.save("selected", {"chosen": chosen, "pool": list(self.pool)})
            result = {"chosen": chosen, "status": "abstained", "holdoutOpened": False}
            if chosen:
                v = self.pool[chosen]
                self.ev.replay(chosen, v, forecasts[chosen])
                self.save(
                    "locked",
                    {
                        "candidate": chosen,
                        "source": v["digest"],
                        "receipt": self.receipts[chosen],
                        "model": sha((HERE / "model.py").read_bytes()),
                        "rules": sha((HERE / "score.py").read_bytes()),
                    },
                )
                _, final = self.measure(4, {chosen: v})
                score = final[chosen]
                result.update(
                    holdoutOpened=True,
                    status="stable" if score["stable"] else "not_supported",
                    halves=[compact({chosen: x})[chosen] for x in score["halves"]],
                )
            self.save("observation", result)
            review = decode(self.call("review", "review", self.evidence(result)))
            check_review(review, self.rows)
            result.update(
                review=review,
                claim=result["status"] == "stable" and review["support"],
                calculatorCalls=self.ev.computer.calls,
                runs=len(self.receipts),
                versions=len(self.pool),
            )
            self.save("result", result)
            return result
        except BaseException as e:
            self.save(
                "failed",
                {
                    "reason": type(e).__name__,
                    "lastBlockAttempted": self.ev.last,
                    "acceptedRuns": list(self.receipts),
                    "acceptedVersions": list(self.pool),
                },
            )
            raise
