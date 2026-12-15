"""Lossless G37 views. No access to solution keys or experimental conditions."""

import hashlib
import json
import subprocess
from pathlib import Path

from contractor_runtime.toolsets.text_artifacts.research import _project
from contractor_runtime.toolsets.text_artifacts.rules import scalar_kind

HERE = Path(__file__).resolve().parent


def require(condition, label):
    if not condition:
        raise ValueError(label)


def pack(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def digest(value):
    return "sha256:" + hashlib.sha256(pack(value)).hexdigest()


def project(pairs):
    """Ask the Go operation for each comparison, then use the unchanged Runtime reader."""
    payload = b"".join(
        ref["revision"].encode() + b"\t" + pack(state) + b"\n" for ref, state in pairs
    )
    results = subprocess.run(
        ["go", "run", str(HERE / "compare.go")],
        input=payload,
        stdout=subprocess.PIPE,
        check=True,
        timeout=120,
    ).stdout.splitlines()
    for (ref, state), raw in zip(pairs, results, strict=True):
        pin = {"ref": ref, "digest": digest(state)}
        data = {"state": pack(state), "comparison": raw}
        original = _project(data, "original", pin)
        typed = join(original)
        require(
            pack(restore(typed)) == pack(original), "lost information in typed view"
        )
        require(max(len(pack(x)) for x in [original, typed]) <= 65536, "view size")
        yield original, typed, json.loads(raw)


def tag(value):
    kind = scalar_kind(value)
    require(kind, "invalid scalar")
    return {"type": kind, "value": value}


def untag(item):
    require(item["type"] == scalar_kind(item["value"]), "incorrect type")
    return item["value"]


def join(control):
    table = control["evidenceTable"]
    answers = {a["id"]: (i, a) for i, a in enumerate(control["observations"])}
    rows = []
    for q, comparison in zip(control["checks"], table["rows"], strict=True):
        row = {key: value for key, value in q.items() if key != "predictions"}
        row.update(readingRef=comparison["readingRef"], measured=comparison["measured"])
        if row["measured"]:
            index, answer = answers[q["id"]]
            row["reading"] = dict(
                tag(answer["observed"]),
                index=index,
                schema=answer["schema"],
                treeDigest=answer["treeDigest"],
            )
        row["cells"] = []
        for version, status in zip(table["versions"], comparison["cells"], strict=True):
            pred = q["predictions"][version.split("@")[0]]
            prediction = tag(pred["value"]) if "value" in pred else pred
            row["cells"].append(
                dict(version=version, forecast=prediction, status=status)
            )
        rows.append(row)
    return {k: control[k] for k in ("goal", "turn", "candidates")} | dict(
        provenance=table["provenance"], rows=rows
    )


def restore(view):
    """Rebuild the unchanged control, including non-sorted observation order."""
    versions = [c["key"] for c in view["candidates"]]
    checks, answers, rows = [], {}, []
    for row in view["rows"]:
        check = {k: row[k] for k in ("id", "question", "channel", "group", "outcomes")}
        check["predictions"] = {}
        if row["measured"]:
            a = row["reading"]
            answers[a["index"]] = dict(
                schema=a["schema"],
                treeDigest=a["treeDigest"],
                id=row["id"],
                observed=untag(a),
            )
        for key, cell in zip(versions, row["cells"], strict=True):
            require(cell["version"] == key, "version order")
            forecast = cell["forecast"]
            check["predictions"][key.split("@")[0]] = (
                {"value": untag(forecast)} if "value" in forecast else forecast
            )
        checks.append(check)
        rows.append(
            dict(
                id=row["id"],
                originGroup=row["group"],
                measured=row["measured"],
                readingRef=row["readingRef"],
                cells=[c["status"] for c in row["cells"]],
            )
        )
    return dict(
        goal=view["goal"],
        turn=view["turn"],
        candidates=view["candidates"],
        checks=checks,
        observations=[answers[i] for i in range(len(answers))],
        evidenceTable=dict(versions=versions, rows=rows, provenance=view["provenance"]),
    )


def claims(view, version, references):
    """Check explicit references, without assigning sufficient/insufficient."""
    statuses = {
        row["id"]: cell["status"]
        for row in view["rows"]
        for cell in row["cells"]
        if cell["version"] == version
    }
    require(statuses, "unknown version")
    require(len({key for key, _ in references}) == len(references), "duplicate ID")
    errors = []
    for key, status in references:
        require(status in ("match", "conflict") and key in statuses, "invalid citation")
        if statuses[key] != status:
            errors.append(dict(id=key, claimed=status, actual=statuses[key]))
    return dict(
        errors=errors,
        empty=not references,
        omittedConflicts=[
            key
            for key, value in statuses.items()
            if value == "conflict" and (key, value) not in references
        ],
    )
