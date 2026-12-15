"""Replay the pinned G36 sample, including the absent final publication."""

import json
from collections import Counter
from pathlib import Path

from views import HERE, claims, digest, pack, project, require

# Human coding of two pre-registered excerpts. Do not infer claims from a bare citation.
EXCERPTS = {
    "t121": (
        "east@1",
        "east@1 forecasts numeric 0 at q3 but '0' was observed",
        [("q3", "conflict")],
    ),
    "t122": (
        "west@1",
        "west@1's typed forecasts match every observed outcome",
        [(f"q{i}", "match") for i in range(1, 7)],
    ),
}


def history(archive=None):
    data = json.loads(
        (HERE.parent / "glm-review-table-20261215/evidence.json").read_bytes()
    )
    rows = data["pilot"] + data["runs"]
    require(len({x["run"] for x in rows}) == len(rows) == 108, "G36 denominator")
    pairs = []
    for r in rows:
        s = data["states"][r["case"]]
        pin = (
            {"ref": r["stateRef"], "digest": r["stateDigest"]}
            if r.get("stateRef")
            else r["intermediate"]["state"]
        )
        require(
            digest(s) == pin["digest"] == r["stateDigest"]
            and digest(s["table"]) == r["tableDigest"],
            "state",
        )
        require(
            all(a["treeDigest"] == r["tableDigest"] for a in s["observations"]),
            "forecast pin",
        )
        pairs.append((pin["ref"], s))
    counts = Counter()
    examples = {}
    archived = {}
    bindings = {}
    for r, (control, view, comparison) in zip(rows, project(pairs), strict=True):
        if r["verified"] and r["version"] == 6:
            archived[r["run"]] = digest(comparison)
            if archive:
                raw = (Path(archive) / r["run"] / "evidence-table.json").read_bytes()
                require(
                    pack(json.loads(raw)) == pack(comparison), "archived table differs"
                )
        bindings[r["run"]] = comparison["state"]
        for row in view["rows"]:
            for cell in row["cells"]:
                counts[cell["status"]] += 1
        if r["case"] in EXCERPTS and r["rep"] == 2 and r["version"] == 6:
            version, excerpt, refs = EXCERPTS[r["case"]]
            require(excerpt in r["reason"], "wrong excerpt")
            audit = claims(view, version, refs)
            require(len(audit["errors"]) == 1, "issue not reproduced")
            row = next(
                row for row in view["rows"] if row["id"] == audit["errors"][0]["id"]
            )
            cell = next(c for c in row["cells"] if c["version"] == version)
            examples[r["case"]] = dict(
                run=r["run"],
                result=r["actual"],
                choice=r["choice"],
                excerpt=excerpt,
                reported=refs,
                audit=audit,
                pair=cell,
                observed=row["reading"],
                pin=comparison["state"],
                originalBytes=len(pack(control)),
                typedBytes=len(pack(view)),
            )
    require(
        len(examples) == 2 and len(archived) == 53 and sum(counts.values()) == 108 * 24,
        "coverage",
    )
    return dict(
        pilot=len(data["pilot"]),
        formal=len(data["runs"]),
        versionsAndObservations=counts,
        distinctStates=len(data["states"]),
        deliveredTables=len(archived),
        comparisonDigest=digest(archived),
        bindingsDigest=digest(bindings),
        examples=examples,
    )


if __name__ == "__main__":
    import sys

    print(json.dumps(history(*sys.argv[1:]), indent=2))
