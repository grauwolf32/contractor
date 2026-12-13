"""Reproduce the V567-019 study with a temporary, source-pinned test overlay."""

from __future__ import annotations

import collections
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TEST = "TestWorkerCompactionContinuesIsolatedWorker"
REPEATS = 2


def overlay(directory: Path) -> dict[str, str]:
    patch = HERE / "measurement.patch"
    paths = re.findall(r"^--- a/(.+)\n", patch.read_text(), re.MULTILINE)
    hashes = re.findall(r"^index (\w+)\.\.(\w+) ", patch.read_text(), re.MULTILINE)
    shutil.copytree(
        ROOT / "runtime/src",
        directory / "runtime/src",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    replacements = {}
    for name in paths:
        if name.endswith(".go"):
            (directory / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, directory / name)
            replacements[str(ROOT / name)] = str(directory / name)

    def verify(side):
        for name, pair in zip(paths, hashes, strict=True):
            actual = subprocess.check_output(
                ["git", "hash-object", directory / name], text=True
            )
            if actual.strip() != pair[side]:
                raise ValueError(f"measurement source mismatch for {name}")

    verify(0)
    subprocess.run(
        ["git", "apply", "--no-index", "--unidiff-zero", str(patch)],
        cwd=directory,
        check=True,
    )
    verify(1)
    manifest = directory / "overlay.json"
    manifest.write_text(json.dumps({"Replace": replacements}))
    return dict(
        os.environ,
        GOFLAGS=f"-overlay={manifest}",
        PYTHONPATH=str(directory / "runtime/src"),
    )


def checkpoint(case, rows):
    """Match only the compactor sequence. Exclude ordinary main-model captures."""

    def one(tag):
        [row] = [values for kind, _, values in rows if kind == tag]
        return row

    seq, charge, validate, source, tokens = one("CPCHARGE")
    last, marker, generation, retained = one("CPMARKER")
    calls, public_tokens = one("CPTOTAL")
    if (
        last != seq + 1
        or generation != 1
        or tokens != 420
        or (calls, public_tokens) != (13, 82760)
    ):
        raise ValueError(f"inconsistent generation or charge in {case}")
    names = ["context", "before_compactor"]
    if case.endswith("/on"):
        names.append("model_content")
    names.extend(["after_compactor", "checkpoint"])
    operations = []
    for index, name in enumerate(names, last + 1 - len(names)):

        def operation(tag, name=name, index=index):
            return [
                values[1:]
                for kind, owner, values in rows
                if kind == tag and owner == name and values[0] == index
            ]

        servers, clients = operation("CPSERVER"), operation("CPCLIENT")
        if not servers or len(servers) != len(clients) or len(servers) > 2:
            raise ValueError(f"incomplete {case} {name}")
        for server, client in zip(servers, clients, strict=True):
            request, reply, decode, checks, host, validate_result, encode = server
            before, rpc, after, pack, unpack = client
            codec = pack + unpack + decode + encode
            wait = before + after - pack - unpack
            transport = rpc - sum(server[2:])
            if min(wait, transport) < 0:
                raise ValueError(f"invalid clock intervals in {case} {name}")
            operations.append(
                {
                    "name": name,
                    "request": request,
                    "reply": reply,
                    "codec": codec,
                    "queue": wait,
                    "transport": transport,
                    "checks": checks + validate_result,
                    "host": host,
                }
            )
    return {
        "case": case,
        "source": source,
        "retained": retained,
        "charge": charge,
        "validate": validate,
        "marker": marker,
        "retries": len(operations) - len(names),
        "operations": operations,
    }


def parse(stream):
    active = {}
    completed = []
    excluded = []
    for line in stream:
        event = json.loads(line)
        test = event.get("Test", "")
        if test.count("/") != 3 or not test.startswith(TEST + "/"):
            continue
        case = test.split("/", 1)[1]
        if event["Action"] == "run":
            active[case] = []
        if event["Action"] == "output":
            match = re.search(
                r" MEASURE (CP[A-Z]+) ([a-z_]+) ((?:\d+ )*\d+)$", event["Output"]
            )
            if match:
                tag, name, data = match.groups()
                active[case].append((tag, name, list(map(int, data.split()))))
        if event["Action"] in {"pass", "fail", "skip"}:
            rows = active.pop(case)
            if event["Action"] == "pass":
                completed.append(checkpoint(case, rows))
            else:
                excluded.append(case)
    return completed, excluded + list(active)


def main():
    if not os.environ.get("CONTRACTOR_TEST_DATABASE_URL"):
        sys.exit("Set CONTRACTOR_TEST_DATABASE_URL to disposable PostgreSQL.")
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(
            [
                "go",
                "test",
                "-json",
                "-tags=e2e",
                f"-count={REPEATS}",
                "-parallel=2",
                "-timeout=30m",
                "-v",
                "-run",
                f"^{TEST}$/.*",
                "./tests/e2e",
            ],
            env=overlay(Path(work)),
            cwd=ROOT,
            stdout=subprocess.PIPE,
            check=False,
        )
        samples, excluded = parse(result.stdout.splitlines())
        print(json.dumps({"samples": samples, "excluded": excluded}, indent=2))
        expected = collections.Counter(
            "/".join(case)
            for case in itertools.product(
                ("streamline", "router"), ("first", "large"), ("on", "off")
            )
            for _ in range(REPEATS)
        )
        if (
            result.returncode
            or excluded
            or collections.Counter(s["case"] for s in samples) != expected
        ):
            sys.exit("Incomplete checkpoint matrix")


if __name__ == "__main__":
    main()
