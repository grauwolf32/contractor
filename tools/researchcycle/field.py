"""One Writer, four measured probes, no commands or code from a proposed hypothesis."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from experiment import bounded, canonical, digest
from policy import Fact, Question, State, decide
from strategies import Turn, select_action

LIMIT = 4
ARMS = ("naive", "adaptive")
OPS = "AEI"
KINDS = "NTLRW"
BREAK = {"L": "\n", "R": "\r", "W": "\r\n"}
PROBE = re.compile(r"[AEI][NTLRW][NTLRW]")
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,30}")


def inputs(code):
    if not PROBE.fullmatch(code):
        raise ValueError("use one operation and two text codes")
    op, left, right = code
    current = "" if left == "N" else "x" + BREAK.get(left, "")
    addition = "" if right == "N" else BREAK.get(right, "") + "y"
    return op, current, addition


def breaks(value):
    return len(re.findall(r"\r\n|\r|\n", value))


def parse_rule(args):
    if args == ["none"]:
        return None
    if len(args) != 4 or args[0] not in ("extra", "missing"):
        raise ValueError("expected extra/missing OPS ENDS STARTS or none")
    for group, allowed in zip(args[1:], (OPS, KINDS, KINDS), strict=True):
        if not group or len(set(group)) != len(group) or not set(group) <= set(allowed):
            raise ValueError("invalid or duplicate code in condition")
    return args


def parse_forecasts(args, names=(), facts=()):
    if not args:
        raise ValueError("missing forecasts")
    if not facts:
        names = tuple(args[0].split("-"))
        args = args[1:]
        if (
            len(names) != 3
            or len(set(names)) != 3
            or not all(NAME.fullmatch(k) for k in names)
        ):
            raise ValueError("name three distinct hypotheses joined by hyphens")
    if not 2 <= len(args) <= 4:
        raise ValueError("propose two to four checks")
    rows = []
    used = {f.origin for f in facts}
    for spec in args:
        code, _, values = spec.partition(":")
        inputs(code)
        if code in used or not re.fullmatch(r"[0-9]{3}", values):
            raise ValueError("propose distinct unseen checks with three digits each")
        used.add(code)
        rows.append(Question(code, code, tuple(map(int, values))))
    return names, tuple(rows)


def choose(arm, args, names, facts):
    if arm not in ARMS or not args or len(facts) >= LIMIT:
        raise ValueError("invalid arm, empty proposal or exhausted budget")
    if arm == "naive":
        if len(args) != 1:
            raise ValueError("one probe required")
        inputs(args[0])
        if any(f.origin == args[0] for f in facts):
            raise ValueError("already observed")
        return names, args[0], (), "worker", ()
    names, questions = parse_forecasts(args, names, facts)
    rank = decide(State(names, facts, questions, 0, False)).rank
    turn = Turn(names, facts, questions, rank, (), LIMIT - len(facts))
    action, reason = select_action("adaptive", turn, None)
    if action == "stop":
        raise ValueError("predict at least one difference between hypotheses")
    selected = next(q for q in questions if action == "observe " + q.name)
    return names, selected.name, selected.predictions, reason, rank


def replay(arm, proposals, subject):
    """Only call a trusted historical transform. The Worker supplies data."""
    if not 1 <= len(proposals) <= LIMIT:
        raise ValueError("invalid step count")
    names, facts, steps = (), (), []
    for args in proposals:
        if (
            not isinstance(args, list)
            or not 1 <= len(args) <= 5
            or any(type(x) is not str or len(x) > 96 for x in args)
        ):
            raise ValueError("proposal bounds")
        names, code, predictions, reason, rank = choose(arm, args, names, facts)
        output = subject(*inputs(code))
        observed = breaks(output)
        facts += (Fact(code, observed, predictions),)
        after = decide(State(names, facts, (), 0, False)).rank if names else ()
        steps.append(
            {
                "proposal": args,
                "selected": code,
                "reason": reason,
                "predictions": predictions,
                "before": rank,
                "output": output,
                "observed": observed,
                "after": after,
            }
        )
    return {"arm": arm, "names": names, "steps": steps}


def store_once(path, data):
    raw = canonical(data)
    if len(raw) > 16384:
        raise ValueError("record size")
    if path.exists():
        if bounded(path, 16384) != raw:
            raise ValueError("different request for this step")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)


def execute(root: Path, argv, subject):
    if (
        len(argv) < 3
        or argv[0] not in ARMS
        or argv[1] not in ("1", "2", "3", "4", "finish")
    ):
        raise ValueError("use ARM STEP PROPOSAL")
    arm, phase, *args = argv
    stop = phase == "finish"
    count = LIMIT if stop else int(phase) - 1
    proposals = []
    for i in range(1, count + 1):
        path = root / f"step{i}.json"
        if not path.exists():
            raise ValueError("missing prior step")
        prior = json.loads(bounded(path, 16384))
        if prior["arm"] != arm:
            raise ValueError("changed arm")
        proposals.append(prior["args"])
    if not stop:
        trial = replay(arm, proposals + [args], subject)
        store_once(root / f"step{phase}.json", {"arm": arm, "args": args})
        return trial["steps"][-1]
    result = replay(arm, proposals, subject)
    result["rule"] = parse_rule(args)
    note = bounded(root / "diagnosis.txt", 1600).decode().strip()
    if not note or "PENDING" in note:
        raise ValueError("write your diagnosis first")
    result["diagnosis"] = note
    result["source"] = digest(bounded(root / "subject.py", 32768))
    store_once(root / "report.json", result)
    return {"status": "DONE", "spent": count}


if __name__ == "__main__":
    from subject import measure

    try:
        print(canonical(execute(Path.cwd(), sys.argv[1:], measure)).decode())
    except (ValueError, OSError) as exc:
        print("Rejected:", str(exc)[:96])
        sys.exit(2)
