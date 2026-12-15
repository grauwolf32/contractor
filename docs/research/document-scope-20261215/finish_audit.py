"""Offline D02 finish-tool measurement. Input stays in the private trace directory."""

import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path


def frames(root, row):
    spans = {}
    for path in (root / row["run"]).glob("*.json"):
        raw = path.read_bytes()
        if path.stem != hashlib.sha256(raw).hexdigest():
            raise ValueError("trace digest")
        for group in json.loads(raw)["resourceSpans"]:
            meta = {
                a["key"]: a["value"].get("stringValue") for a in group["resource"]["attributes"]
            }
            if meta["contractor.run.id"] != row["run"]:
                raise ValueError("run")
            stage = meta["contractor.stage_execution.id"]
            for scope in group["scopeSpans"]:
                for s in scope["spans"]:
                    if s["name"] not in ("contractor.worker.model", "contractor.worker.tool"):
                        continue
                    a = {x["key"]: next(iter(x["value"].values())) for x in s["attributes"]}
                    spans[s["traceId"], s["spanId"]] = (
                        int(s["startTimeUnixNano"]),
                        stage,
                        s["name"].split(".")[-1],
                        a,
                    )
    grouped = collections.defaultdict(list)
    for _, stage, kind, a in sorted(spans.values(), key=lambda x: x[0]):
        grouped[stage].append((kind, a))
    return grouped.values()


def measure(root, row):
    name = "finish_" + row["key"].split("-")[1] + "_pass"
    counts = collections.Counter()
    lengths = []
    for events in frames(root, row):
        calls = [
            i for i, (kind, a) in enumerate(events) if kind == "tool" and a["tool.name"] == name
        ]
        if not calls:
            continue
        counts["stages"] += 1
        counts["firstRejected"] += int(events[calls[0]][1]["outcome"] == "failed")
        for n, i in enumerate(calls):
            event = events[i][1]
            args = json.loads(event["contractor.input"])
            before = next(a for kind, a in reversed(events[:i]) if kind == "model")
            schemas = [
                t for t in json.loads(before["gen_ai.tool.definitions"]) if t.get("name") == name
            ]
            if len(schemas) != 1:
                raise ValueError("declaration")
            schema = schemas[0]
            fields = schema["parameters"]["properties"]
            counts["calls"] += 1
            counts["limitInProse"] += int("512" in schema["description"])
            counts["limitInSchema"] += int("maxLength" in fields["reviewed"])
            if "resolved" in fields:
                counts["groupCalls"] += 1
                counts["freeFormResolutions"] += int(
                    fields["resolved"]["items"].get("additionalProperties") is True
                )
            if event["outcome"] != "failed":
                result = json.loads(event["contractor.output"])
                counts["ready" if result.get("ready") else "diagnostic"] += 1
                continue
            lengths.append([len(args["reviewed"]), len(args["remaining"])])
            counts["failed"] += 1
            counts["rejectedToolMs"] += int(event["duration.ms"])
            if n + 1 >= len(calls):
                continue
            j = calls[n + 1]
            new = json.loads(events[j][1]["contractor.input"])
            counts["followedByFinish"] += 1
            counts["againFailed"] += int(events[j][1]["outcome"] == "failed")
            counts["remainingChanged"] += int(args["remaining"] != new["remaining"])
            counts["remainingCleared"] += int(
                bool(args["remaining"].strip()) and not new["remaining"].strip()
            )
            counts["onlyReviewedChanged"] += int(
                [k for k in args if args[k] != new[k]] == ["reviewed"]
            )
            if j != i + 2 or events[i + 1][0] != "model":
                continue
            model = events[i + 1][1]
            parts = [
                p
                for m in json.loads(model["gen_ai.output.messages"])
                for p in m["parts"]
                if p["type"] == "tool_call"
            ]
            if len(parts) != 1 or parts[0]["name"] != name:
                continue
            counts["direct"] += 1
            counts["genericErrorInPrompt"] += int(
                "Describe reviewed work and remaining work in at most 512 characters each"
                in model["gen_ai.input.messages"]
            )
            for field in ("input_tokens", "output_tokens", "cache_read.input_tokens"):
                counts[field] += int(model.get("gen_ai.usage." + field, 0))
    if sorted(lengths) != row["finish"]["rejectedArgumentLengths"]:
        raise ValueError("evidence mismatch")
    return counts


def main():
    report = json.loads(Path(sys.argv[1]).read_bytes())
    totals = collections.Counter()
    rows = {}
    for row in report["runs"]:
        k = row["key"]
        if not k.startswith("pilot") and k.endswith("-main"):
            rows[k] = measure(Path(sys.argv[2]), row)
            totals.update(rows[k])
    lengths = [
        i
        for row in report["runs"]
        if row["key"] in rows
        for i, j in row["finish"]["rejectedArgumentLengths"]
    ]
    if len(rows) != 12 or totals["calls"] != 113 or totals["failed"] != 68:
        raise ValueError("D02 denominator")
    print(
        json.dumps(
            dict(totals=totals, medianRejectedLength=statistics.median(lengths), runs=rows),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
