"""Load the immutable numerical projection of the 2026-12-12 review packets."""

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / ".local/docs/research/trace-accounting-20261212"
SNAPSHOT_SHA256 = "60c1422503ffcebb224db0436d9955cdfe0f9940d8cb9013fa5e6e9e82534c18"
PROFILES = ("current", "exact", "selection", "context")


@dataclass(frozen=True)
class Run:
    tokens: int
    compaction: int
    checkpoints: int
    before_submit: int
    failed: bool
    grade: str
    offsets: tuple[int, ...]
    literal: str
    family: str

    @property
    def generator(self):
        return not self.grade


def read_pinned(path, digest):
    with path.open("rb") as stream:
        raw = stream.read(64 * 1024 + 1)
    if len(raw) > 64 * 1024 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{path.name}: snapshot digest mismatch")
    return raw.decode("utf-8")


def gather(members, text):
    """Keep ledger order. Missing, duplicated and interchanged Run IDs are errors."""
    grouped = {key: [] for key in members}
    for line, row in enumerate(csv.DictReader(io.StringIO(text)), 2):
        ref = row["run"]
        key = ref[:3]
        if key not in grouped or ref != f"{key}-R{len(grouped[key]) + 1:02d}":
            raise ValueError(f"line {line}: out-of-order or duplicate Run")
        run = Run(
            int(row["tokens"]),
            int(row["compaction_tokens"]),
            int(row["checkpoints"]),
            int(row["before_submit"]),
            row["outcome"] == "failed",
            row["grade"],
            tuple(map(int, row["read_offsets"].split())),
            row["literal"],
            row["group"],
        )
        if (
            row["outcome"] not in ("failed", "succeeded")
            or run.tokens <= 0
            or not 0 <= run.compaction <= run.tokens
            or not 0 <= run.before_submit <= run.checkpoints
            or any(not 0 <= n <= run.checkpoints for n in run.offsets)
            or tuple(sorted(run.offsets)) != run.offsets
        ):
            raise ValueError(f"{ref}: inconsistent usage or checkpoint history")
        # In this specific series every checker returned one graded result.
        if row["role"] == "generate":
            if run.grade or run.literal or run.family:
                raise ValueError(f"{ref}: grade on generator")
        elif (
            row["role"] != "check"
            or run.grade not in ("useful", "limited")
            or run.failed
            or run.offsets
            or not run.literal
            or bool(run.family) != (members[key]["case"] == "crapi-workshop")
        ):
            raise ValueError(f"{ref}: inconsistent check record")
        grouped[key].append(run)
    if sum(map(len, grouped.values())) != 203:
        raise ValueError("expected 203 Runs")
    for key, runs in grouped.items():
        if not runs or not runs[-1].generator or any(r.failed for r in runs[:-1]):
            raise ValueError(f"{key}: unexpected terminal Run")
    return grouped


def load_snapshot(folder=DATA):
    snapshot = json.loads(read_pinned(folder / "snapshot.json", SNAPSHOT_SHA256))
    ledger = read_pinned(folder / "runs.csv", snapshot["runs_sha256"])
    return snapshot, gather(snapshot["members"], ledger)
