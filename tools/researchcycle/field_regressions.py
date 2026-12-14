"""Read the revision pair from the local history. Only the evaluator sees both."""

import asyncio
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

REVS = {
    "paging": "a4967ee45f5be89069e23a82eb6060d9360798b1",
    "edit": "7c52a8836d12d8ee89f1ed0d8af2339a80189861",
    "excerpt": "b30ae796c6bdff19762151de1ce55469f0370300",
    "cost": "3f609a8c3d7b51c6c26997c8e30fb80f511c6950",
}


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=Path(__file__).resolve().parents[2]
    )


def both(case, rows):
    result = []
    for rev in [REVS[case] + "^", REVS[case]]:
        commit = git("rev-parse", rev).decode().strip()
        with tempfile.TemporaryDirectory() as d:
            raw = git("archive", commit, "runtime/src/contractor_runtime")
            with tarfile.open(fileobj=io.BytesIO(raw)) as t:
                t.extractall(d, filter="data")
            vals = json.loads(
                subprocess.check_output(
                    [sys.executable, "-B", __file__, case],
                    input=json.dumps(rows).encode(),
                    env={**os.environ, "PYTHONPATH": d + "/runtime/src"},
                )
            )
            result.append({"commit": commit, "values": vals})
    return result


def load(case):
    if case == "cost":
        from contractor_runtime.contracts.reports import ExecutionMetrics
        from pydantic import ValidationError

        def measure(logical, charged, duration):
            group = {
                "model": "worker-model",
                "phase": "main",
                "source": "gateway",
                "calls": charged,
                "amount": "0.1",
            }
            try:
                ExecutionMetrics.model_validate(
                    {
                        "modelCalls": logical,
                        "durationMs": duration,
                        "tools": {},
                        "llmCost": {
                            "currency": "USD",
                            "calls": charged,
                            "groups": [group],
                        },
                    }
                )
            except ValidationError as e:
                if "LLM cost omits logical model calls" not in str(e):
                    raise
                return False
            return True

        return measure
    if case == "edit":
        from contractor_runtime.toolsets.edit_files import tools as t

        async def invoke(action):
            return action()

        def measure(first, target, query):
            a, b, c = (
                {"lf": "\n", "cr": "\r", "crlf": "\r\n"}[x]
                for x in (first, target, query)
            )

            def replace(_path, transform):
                return transform("header" + a + "token" + b + "tail")

            session = SimpleNamespace(_writer=SimpleNamespace(update_text=replace))
            client = SimpleNamespace(_session=session, _invoke=invoke)
            try:
                changed = asyncio.run(
                    t.EditTextTool.__call__(
                        client, "sample.txt", "token" + c, "changed"
                    )
                )
                return "changed" in changed
            except t.FilesystemToolError as e:
                if "workspace_edit_match_invalid" not in str(e):
                    raise
                return False

        return measure
    from contractor_runtime.toolsets.filesystem import tools as t

    if case == "paging":

        def measure(limit, matching, tail):
            paths = tuple("a" + str(j) for j in range(matching)) + tuple(
                "b" + str(j) for j in range(tail)
            )
            _entries, index, _ = t._scan_page(
                paths, 0, limit, lambda p: p.startswith("a")
            )
            return index < len(paths)

        return measure

    def measure(prefix, size, padding):
        marker = "Q" * size
        item = SimpleNamespace(
            path="one.txt", text="x" * prefix + marker + "z" * padding
        )
        matcher = t._grep_matcher(marker, False, True)
        kwargs = {
            "files": (item,),
            "root": "",
            "glob": SimpleNamespace(matches=lambda x: True),
            "matcher": matcher,
            "file_index": 0,
            "line_index": 0,
            "limit": 1,
            "cancelled": threading.Event(),
        }
        if "regex" in t._scan_grep.__annotations__:
            kwargs["regex"] = False
        report = t._scan_grep(**kwargs)
        return marker in report.matches[0]["excerpt"]

    return measure


def verify(path):
    data = json.loads(Path(path).read_bytes())
    if set(data["projects"]) != set(REVS):
        raise ValueError("unexpected projects")
    for name, p in data["projects"].items():
        case = p["case"]
        keys = list(case["fields"])
        if set(keys) != set(ORDER[name]):
            raise ValueError("fields")
        items = case["material"]["observations"] + case["menu"]["checks"] + p["control"]
        if len(items) != 20:
            raise ValueError("expected 20 examples")
        rows = [[x["values"][k] for k in ORDER[name]] for x in items]
        if both(name, rows) != p["pair"]:
            raise ValueError("revision mismatch")
        print(name, len(rows), "pairs matched")


ORDER = {
    "cost": ["logical", "charged", "duration"],
    "paging": ["limit", "matching", "tail"],
    "excerpt": ["prefix", "size", "padding"],
    "edit": ["first", "target", "query"],
}

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--verify":
        verify(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] in REVS:
        f = load(sys.argv[1])
        print(json.dumps([f(*r) for r in json.load(sys.stdin)]))
    else:
        raise SystemExit(
            "Pass --verify and the G31 evidence path from the Contractor runtime environment."
        )
