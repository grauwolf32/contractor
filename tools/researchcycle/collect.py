"""Bounded collection of isolated producer outputs, independent of transport.

Generation preserves every list element. Forecast collection aligns a fixed
menu; it neither observes a result nor promotes a hypothesis.
"""

from __future__ import annotations

from documents import MAX_BYTES, decode, encoded_proposal, fields
from experiment import canonical, digest


def align(keys, left, right):
    """Strict two-input alignment; zero is a value, absence is an error."""
    if (
        type(keys) is not list
        or len(keys) > 16
        or any(type(k) is not str or not k for k in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("expected keys")
    expected = set(keys)
    columns = []
    for rows in (left, right):
        if type(rows) is not list or len(rows) != len(keys):
            raise ValueError("incomplete keys")
        index = {}
        for row in rows:
            fields(row, "id value")
            key = row["id"]
            if type(key) is not str or key not in expected or key in index:
                raise ValueError("duplicate or foreign key")
            index[key] = row["value"]
        columns.append(index)
    return [[col[key] for col in columns] for key in keys]


def assemble(plan, deliveries):
    """Slots are bound to exact owned Run outputs by the coordinator before entry."""
    producers = plan["producers"]
    if set(deliveries) != {p["position"] for p in producers}:
        raise ValueError("incomplete collection")
    docs, origins = [], []
    for producer in producers:
        delivery = deliveries[producer["position"]]
        fields(delivery, "runId revision digest raw")
        raw = delivery["raw"]
        if (
            not delivery["runId"]
            or not delivery["revision"]
            or delivery["digest"] != digest(raw)
        ):
            raise ValueError("unbound producer output")
        docs.append(decode(raw))
        origins.append({k: delivery[k] for k in ("runId", "revision", "digest")})
    if plan["purpose"] == "generation":
        combined, lineage = [], []
        for producer, doc, origin in zip(producers, docs, origins, strict=True):
            if type(doc) is not list:
                raise ValueError("producer must return an array")
            lineage.append(
                dict(
                    origin,
                    position=producer["position"],
                    start=len(combined),
                    count=len(doc),
                )
            )
            combined.extend(doc)
        # One element per line keeps the exact handoff readable through bounded
        # filesystem pages without changing values, duplicates or item order.
        raw = b"[" + b",\n".join(canonical(item) for item in combined) + b"]"
        if len(raw) > 2 * MAX_BYTES:
            raise ValueError("combined list byte limit")
        return raw, lineage
    keys = [r["id"] for r in plan["observations"]] + plan["checks"]
    candidates, lineage = [], []
    for producer, doc, origin in zip(producers, docs, origins, strict=True):
        fields(doc, "schema assignment snapshot candidates")
        if (
            doc["schema"] != "research.forecast.v1"
            or doc["assignment"] != plan["id"]
            or doc["snapshot"] != plan["source"]["digest"]
            or type(doc["candidates"]) is not list
            or len(doc["candidates"]) != len(producer["candidates"])
        ):
            raise ValueError("forecast assignment mismatch")
        local_ids = set()
        for position, row in zip(
            producer["candidates"], doc["candidates"], strict=True
        ):
            fields(row, "id rule predictions")
            if (
                type(row["id"]) is not str
                or not 1 <= len(row["id"]) <= 48
                or row["id"] in local_ids
                or type(row["rule"]) is not str
                or not row["rule"].strip()
                or len(row["rule"].encode()) > 8192
            ):
                raise ValueError("invalid rule")
            local_ids.add(row["id"])
            # Independently validate the observation and check sets (8 + 16).
            if type(row["predictions"]) is not list or len(row["predictions"]) != len(
                keys
            ):
                raise ValueError("missing prediction")
            seen = set()
            for pred in row["predictions"]:
                fields(pred, "id value")
                if (
                    type(pred["id"]) is not str
                    or pred["id"] not in keys
                    or pred["id"] in seen
                    or type(pred["value"]) is not int
                    or not 0 <= pred["value"] <= 1000000
                ):
                    raise ValueError("invalid prediction")
                seen.add(pred["id"])
            candidates.append(row)
            lineage.append(
                dict(origin, position=position, localId=row["id"], rule=row["rule"])
            )
    if len(candidates) != 2:
        raise ValueError("two candidate positions required")
    if candidates[0]["rule"] == candidates[1]["rule"]:
        return (
            None,
            lineage,
        )  # Insufficient distinct candidates, not a delivery failure.
    observations = []
    checks = []
    for group, target in (
        ([r["id"] for r in plan["observations"]], observations),
        (plan["checks"], checks),
    ):
        rows = [
            [r for r in candidate["predictions"] if r["id"] in group]
            for candidate in candidates
        ]
        values = align(group, *rows)
        for key, predictions in zip(group, values, strict=True):
            item = {"id": key, "predictions": predictions}
            if target is observations:
                item["observed"] = next(
                    r["observed"] for r in plan["observations"] if r["id"] == key
                )
            target.append(item)
    doc = {
        "schema": "contractor.research.proposals.v1",
        "hypotheses": [r["position"] for r in lineage],
        "observations": observations,
        "checks": checks,
    }
    return encoded_proposal(doc), lineage
