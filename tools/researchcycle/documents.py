"""Strict bounded documents shared by the neutral research adapters (SOP-R29)."""

from __future__ import annotations

import json
from pathlib import Path

from experiment import canonical, digest
from policy import Fact, Question, State, decide

MAX_BYTES = 32768
STRATEGIES = {"adaptive", "explore_verify", "discrimination", "falsification"}


def object_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate member")
        result[key] = value
    return result


def decode(raw, limit=MAX_BYTES):
    if type(raw) is not bytes or len(raw) > limit:
        raise ValueError("document byte limit")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=object_pairs)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("invalid document") from exc


def fields(value, names):
    if type(value) is not dict or set(value) != set(names.split()):
        raise ValueError("document members")


def bounded(path, limit=MAX_BYTES):
    with Path(path).open("rb") as source:
        raw = source.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("document byte limit")
    return raw


def proposal(raw):
    doc = decode(raw)
    fields(doc, "schema hypotheses observations checks")
    if doc["schema"] != "contractor.research.proposals.v1":
        raise ValueError("proposal version")
    if any(type(doc[k]) is not list for k in ("hypotheses", "observations", "checks")):
        raise ValueError("proposal arrays")
    if len(doc["observations"]) > 8:
        raise ValueError("observation limit")
    for row in doc["observations"]:
        fields(row, "id observed predictions")
    for row in doc["checks"]:
        fields(row, "id predictions")
    if any(
        type(r["predictions"]) is not list for r in doc["observations"] + doc["checks"]
    ):
        raise ValueError("prediction arrays")
    state = State(
        tuple(doc["hypotheses"]),
        tuple(
            Fact(r["id"], r["observed"], tuple(r["predictions"]))
            for r in doc["observations"]
        ),
        tuple(
            Question(r["id"], r["id"], tuple(r["predictions"])) for r in doc["checks"]
        ),
        0,
        False,
    )
    rank = decide(state).rank
    observed = {r["id"] for r in doc["observations"]}
    if any(r["id"] in observed for r in doc["checks"]):
        raise ValueError("already observed check")
    return doc, [{"id": key, "disagreements": count} for key, count in rank]


def encoded_proposal(doc):
    raw = canonical(doc)
    proposal(raw)
    return raw


def exact(raw, descriptor):
    fields(descriptor, "ref mediaType sizeBytes digest")
    fields(descriptor["ref"], "namespace name revision")
    if any(type(v) is not str or not v for v in descriptor["ref"].values()):
        raise ValueError("missing exact revision")
    if (
        descriptor["mediaType"] != "application/json"
        or type(descriptor["sizeBytes"]) is not int
        or descriptor["sizeBytes"] != len(raw)
        or descriptor["digest"] != "sha256:" + digest(raw)
    ):
        raise ValueError("exact document mismatch")


def store_once(path, raw):
    """The owner invokes one synchronous writer. Conflicting replay never replaces it."""
    path = Path(path)
    if path.exists():
        if bounded(path, 65536) != raw:
            raise ValueError("changed publication")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(raw)
    temp.replace(path)
