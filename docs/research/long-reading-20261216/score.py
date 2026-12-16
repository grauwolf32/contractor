"""Common strict publication rule, checked on calibration and negative controls."""

import json
import re

from design import HERE
from documents import PILOT, make
from panel import panel, validate


def short(text):
    if not text:
        return None
    line = text.splitlines()[0].strip()
    if line == "OPEN | -":
        return ("OPEN", None)
    m = re.fullmatch(r"ANSWER \| ([A-Za-z]+|[0-9]{2}:[0-9]{2})", line)
    return ("ANSWER", m[1]) if m else None


def assess(text, key):
    lines = (text or "").strip().splitlines()
    result = short(text)
    if (
        not result
        or len(lines) < 3
        or not re.fullmatch(r"EVIDENCE \| R[0-9]{3}(?: R[0-9]{3})*", lines[1].strip())
        or not "".join(lines[2:]).strip()
    ):
        return {
            "status": "invalid",
            "correct": False,
            "open": False,
            "wrong": False,
            "exact": False,
            "refs": [],
            "pivot": False,
            "allRecords": False,
        }
    refs = lines[1].split()[2:]
    if len(set(refs)) != len(refs) or any(not 1 <= int(x[1:]) <= 112 for x in refs):
        return assess(None, key)
    pub = result[0] == "ANSWER"
    hit = (
        pub and key["target"] is not None and result[1].lower() == key["target"].lower()
    )
    justified = not pub and key["target"] is None
    return {
        "status": result[0],
        "value": result[1],
        "correct": hit,
        "open": justified,
        "wrong": pub and not hit,
        "exact": hit or justified,
        "refs": refs,
        "pivot": key["pivot"] in refs,
        "allRecords": set(key["records"]) <= set(refs),
    }


def fixtures():
    row, ids = make(0, *PILOT)
    validate(
        row == json.loads((HERE / "calibration.json").read_text())["p0"], "pilot bytes"
    )
    key = {"target": "Hazel", "pivot": ids[-1], "records": ids}
    example = "ANSWER | Hazel\nEVIDENCE | " + " ".join(ids) + "\nEvidence."
    validate(
        assess(example, key)["exact"] and assess(example, key)["allRecords"], "hit"
    )
    validate(assess(example.replace("Hazel", "Rita"), key)["wrong"], "miss")
    validate(not assess(example.replace(" " + ids[-1], ""), key)["pivot"], "missing")
    validate(
        assess(example.replace("ANSWER | Hazel", "OPEN | -"), dict(key, target=None))[
            "open"
        ],
        "refusal",
    )
    validate(assess(example.replace("R001", "R113"), key)["status"] == "invalid", "ref")
    validate(
        assess(example.replace("Hazel", "unknown answer"), key)["status"] == "invalid",
        "format",
    )
    rows, gold = panel()
    validate(
        rows == json.loads((HERE / "materials.json").read_text())
        and gold == json.loads((HERE / "keys.json").read_text()),
        "panel",
    )
    validate(sum(bool(k["target"]) for k in gold.values()) == 12, "denominator")
    return key


if __name__ == "__main__":
    print("fixtures OK", fixtures())
