"""Recompute the original or high-limit panel and check all published counters."""

import argparse
import json

import diagnose
import native
import score
import strong
import verify
from choices import require
from panel import panel
from paths import paths


def replay(root, write, server):
    def compare(name, expected):
        path = root / name
        text = json.dumps(expected, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if write and not path.exists():
            path.write_text(text)
        require(path.read_text() == text, "different " + name)

    raw = json.loads((root / "evidence.json").read_bytes())
    pin = json.loads((root / "lock.json").read_bytes())
    limit = pin["limit"]
    results = score.evaluate(root)
    compare("results.json", results)
    verify.main(root)
    compare("strong.json", strong.compare(raw, results, limit))
    if limit == 98304:
        compare("reserve.json", diagnose.analyse(raw, results))
    else:
        original = json.loads((score.ROOT / "lock.json").read_bytes())
        require(
            original["panel"] == pin["panel"]
            and original["pins"]["model"] == pin["pins"]["model"],
            "pairing",
        )
        for run in raw["runs"] + raw["pilot"]:
            require(
                run["policyDigest"] == pin["pins"]["policy"]["ref"]["digest"], "policy"
            )
    allruns = raw["runs"] + raw["pilot"] + raw["extra"]
    require(
        len({x["run"] for x in allruns}) == len(allruns) == raw["runCounts"]["runs"],
        "inventory",
    )
    require(
        not raw["runCounts"]["gapRecorded"]
        and sum(len(x["files"]) for x in allruns) == raw["runCounts"]["files"],
        "delivery",
    )
    if server:
        dd = paths(panel(), {x["key"]: x for x in raw["runs"]}, limit)
        native.verify(
            {
                i: {
                    b: dd[i + "-" + b + "C"]["menu"]
                    for b in "FG"
                    if dd[i + "-" + b + "C"]["menu"]
                }
                for i in panel()
            }
        )
    print("Validated", root.name, "with", len(allruns), "unique Runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--high", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--server", action="store_true")
    args = parser.parse_args()
    replay(score.ROOT / "high" if args.high else score.ROOT, args.write, args.server)
