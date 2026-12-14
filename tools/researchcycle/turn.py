"""Bounded, single-writer transport for the five-selector offline experiment."""

import json
import sys
from pathlib import Path

from experiment import bounded, canonical, digest
from strategies import STRATEGIES, simulate

BUDGET = 4
SOURCES = ("policy.py", "experiment.py", "strategies.py", "turn.py")
DONE = "DONE. Publish report.json now."


class NeedAction(Exception):
    """The visible prefix has no reply for its last turn."""


def advance(world, mode, commands):
    if mode not in STRATEGIES or len(commands) > BUDGET:
        raise ValueError("invalid experiment")
    position = 0

    def choose(prompt):
        nonlocal position
        if position == len(commands):
            raise NeedAction(prompt)
        position += 1
        return commands[position - 1]

    try:
        record = simulate(world, mode, budget=BUDGET, model=choose)
    except NeedAction as pause:
        return f"TURN {position + 1}\n{pause}", None
    if position != len(commands):
        raise ValueError("action after terminal decision")
    return DONE, record


def write_once(path, data):
    if path.exists():
        if bounded(path, 65536) != data:
            raise ValueError("different result")
        return
    temp = path.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def run(root, args):
    if not 1 <= len(args) <= 4 or any(len(x) > 48 for x in args):
        raise ValueError("invalid command")
    mode = args[0]
    raw = bounded(root / "world.json", 16384)
    world = json.loads(raw)
    code = {
        name: digest((Path(__file__).with_name(name)).read_bytes()) for name in SOURCES
    }
    receipt = digest(canonical([mode, BUDGET, digest(raw), code]))
    actions = []
    step = 0
    if len(args) > 1:
        if mode != "naive" or len(args) < 3 or args[1] not in ("1", "2", "3", "4"):
            raise ValueError("expected naive turn number and command")
        step = int(args[1])
    for number in range(1, step + 1):
        path = root / f"choice{number}.json"
        if number == step:
            actions.append(" ".join(args[2:]))
        else:
            if not path.exists():
                raise ValueError("missing earlier turn")
            saved = json.loads(bounded(path, 512))
            if saved["receipt"] != receipt:
                raise ValueError("different request")
            actions.append(saved["action"])
    message, report = advance(world, mode, actions)
    if step:
        write_once(path, canonical({"receipt": receipt, "action": actions[-1]}))
    if report is not None:
        payload = canonical({"receipt": receipt, "code": code, **report})
        if len(payload) > 65536:
            raise ValueError("report size")
        write_once(root / "report.json", payload)
    return message


if __name__ == "__main__":
    try:
        print(run(Path.cwd(), sys.argv[1:]))
    except ValueError as exc:
        print("Invalid request:", str(exc)[:96])
        sys.exit(2)
