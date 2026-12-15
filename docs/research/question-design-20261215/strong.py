"""Re-use a live verdict only on exactly the same state as the stronger ranking."""

import json

from choices import LIMIT, digest, quality, require, snapshot
from panel import panel, reading, row, visible
from score import ROOT


def compare(evidence, results, limit=LIMIT):
    logs = {x["key"]: x for x in evidence["runs"]}
    outputs = []
    for i, c in sorted(panel().items()):
        fixed = [row(c, x) for x in c["fixed"]]
        index = max(range(len(fixed)), key=lambda j: quality(fixed[j]))
        q = fixed[index]
        s = snapshot(visible(c), q, reading(c, q["input"]), True)
        actual = [
            p
            for p in results["paths"]
            if p["case"] == i
            and p["condition"] == "closed"
            and p["input"] == q["input"]
            and p["review"]
        ]
        require(len({x["review"] for x in actual}) <= 1, "ambiguous replay")
        out = {
            "case": i,
            "index": index,
            "singles": quality(q)[0],
            "paired": [x["arm"] for x in actual],
        }
        if actual:
            r = logs[actual[0]["review"]]
            require("sha256:" + r["inputHash"] == digest(s), "replay")
            choice = None
            if r["native"] == "succeeded" and r["tokens"] <= limit:
                choice = r["output"]["candidate"]
            out.update(
                review=r["key"],
                tokens=r["tokens"],
                choice=choice,
                right=choice == c["truth"],
                wrong=bool(choice and choice != c["truth"]),
            )
        outputs.append(out)
    return outputs


if __name__ == "__main__":
    print(
        json.dumps(
            compare(
                json.loads((ROOT / "evidence.json").read_bytes()),
                json.loads((ROOT / "results.json").read_bytes()),
            ),
            indent=2,
            sort_keys=True,
        )
    )
