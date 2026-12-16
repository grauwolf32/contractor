"""Frozen G45 design. One reading task per document, both Runtime builds."""

import json
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
G43 = HERE.parent / "long-reading-20261216"
sys.path.insert(0, str(G43))
from design import BUDGET, source  # noqa: E402

REVISIONS = {
    "A": "c212e4ddcb811c2971565f9c82bf45216039594c",
    "B": "d6d07c8bd0f9da6e1c87c120ac5a39bc228184fb",
}
ARMS = tuple(REVISIONS)


def load43(name):
    return json.loads((G43 / (name + ".json")).read_bytes())


def cases():
    rows = load43("materials") | load43("calibration")
    return {
        name: dict(row, goal=f"File g45-{name}.\n" + row["goal"])
        for name, row in rows.items()
    }


def plan():
    kinds = {"p0": "C"}
    batches = []
    for side, letter in enumerate("ab"):
        for start in (1, 5):
            batch = []
            for j in range(4):
                name = f"d{start + j}{letter}"
                kinds[name] = "IC"[(side + j) % 2]
                for arm in ("AB" if (j // 2 + side) % 2 == 0 else "BA"):
                    batch.append(name + "-" + arm)
            batches.append(batch)
    return {
        "revisions": REVISIONS,
        "workflows": kinds,
        "pilot": ["p0-A", "p0-B"],
        "waves": ["AB", "AB", "BA", "BA"],
        "batches": batches,
        "concurrency": 8,
        "maxTotalTokens": BUDGET,
        "sha256": {
            name: sha256(source(row).encode()).hexdigest()
            for name, row in cases().items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2, sort_keys=True))
