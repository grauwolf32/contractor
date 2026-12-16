"""Generate G47 design from the unmodified reader assignments in G43-C."""

import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
G43 = HERE.parent / "long-reading-20261216"
sys.path.insert(0, str(G43))
from design import BUDGET, workflow

ARMS = "RAP"
GATEWAY = "research-g47"
MODEL = "openrouter/deepseek/deepseek-v4.1-flash-1214"


def cases():
    rows = {}
    for name in ("materials", "calibration"):
        rows.update(json.loads((G43 / (name + ".json")).read_bytes()))
    return {
        k: dict(r, goal="Volume G47-" + k + ".\n" + r["goal"]) for k, r in rows.items()
    }


def design():
    w = workflow("C")
    w["metadata"]["name"] = GATEWAY
    workers = w["spec"]["executionConfig"]["workers"]
    del workers["llmGateway"], workers["credential"]
    return w


def schedule():
    # 6 assignments per batch, reversing physical placement as we rotate order.
    batches = []
    orders = list(itertools.permutations(ARMS))
    for j in range(8):
        i = j % 4 + 1
        docs = [
            f"d{i}" + ("a" if j < 4 else "b"),
            f"d{i + 4}" + ("b" if j < 4 else "a"),
        ]
        batch = []
        for t in range(3):
            for d, doc in enumerate(docs):
                k = orders[(2 * j + d) % 6][t]
                batch.append({"case": doc, "arm": k, "node": 1 + (j + d) % 2})
        batches.append(batch)
    return batches


if __name__ == "__main__":
    print(
        json.dumps(
            {"batches": schedule(), "cap": BUDGET, "workflow": design()},
            indent=2,
            sort_keys=True,
        )
    )
