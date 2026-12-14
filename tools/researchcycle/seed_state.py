"""Turn two exact generation lists into the shared table and SOP-R37 state."""

from __future__ import annotations

import re

from documents import MAX_BYTES, decode, fields
from experiment import canonical, digest

MAX_STATE_BYTES = 2 * MAX_BYTES
_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,47}")


def _identifier(value):
    if type(value) is not str or not _ID.fullmatch(value):
        raise ValueError("invalid local identifier")
    return value


def _text(value, limit, *, empty=False):
    if (
        type(value) is not str
        or len(value.encode()) > limit
        or (not empty and not value.strip())
    ):
        raise ValueError("invalid seed text")
    return value


def _scalar(value):
    if (
        (type(value) is str and value.strip() and len(value) <= 160)
        or type(value) is bool
        or (type(value) is int and -(2**31) <= value < 2**31)
    ):
        return canonical(value)
    raise ValueError("invalid scalar")


def validate_menu(plan):
    checks, facts = plan["checks"], plan["observations"]
    if not 1 <= len(checks) or len(checks) + len(facts) > 24:
        raise ValueError("seed menu bound")
    keys = [_identifier(k) for k in checks]
    for row in facts:
        fields(row, "id observed")
        _scalar(row["observed"])
        keys.append(_identifier(row["id"]))
    if len(set(keys)) != len(keys):
        raise ValueError("repeated question")
    return keys


def verify_source(plan, raw):
    doc = decode(raw)
    fields(doc, "goal questions observations")
    _text(doc["goal"], 1024)
    if (
        digest(raw) != plan["source"]["digest"]
        or canonical(doc["observations"]) != canonical(plan["observations"])
        or type(doc["questions"]) is not list
        or len(doc["questions"]) > 24
    ):
        raise ValueError("mismatched source")
    domains = {}
    for q in doc["questions"]:
        fields(q, "id question channel group outcomes")
        key = _identifier(q["id"])
        _identifier(q["group"])
        _text(q["question"], 512)
        if key in domains or q["channel"] not in ("fact", "evidence"):
            raise ValueError("repeated question or invalid channel")
        options = q["outcomes"]
        if type(options) is not list or not 2 <= len(options) <= 16:
            raise ValueError("outcome count")
        domains[key] = {_scalar(x) for x in options}
        if len(domains[key]) != len(options):
            raise ValueError("duplicate typed outcome")
    if list(domains) != validate_menu(plan):
        raise ValueError("changed question order")
    for item in plan["observations"]:
        if _scalar(item["observed"]) not in domains[item["id"]]:
            raise ValueError("invalid source outcome")
    return doc, domains


def verify_consumer(wf, actions):
    """The measured action here is forwarding a frozen decision, with zero share."""
    stages = wf["stages"]
    if (
        not 1 <= len(stages) <= 16
        or set(wf["inputs"]) != {"state", "source"}
        or wf["parameters"]
        or wf["tokenBudget"]["maxTotalTokens"] != 0
        or any(
            x["required"] is not True or x["mediaTypes"] != ["application/json"]
            for x in wf["inputs"].values()
        )
    ):
        raise ValueError("seed consumer contract")
    operations = [x.get("operation", {}).get("ref") for x in stages.values()]
    if operations.count("research-next@1") != 1 or not set(operations) <= {
        "research-next@1",
        "artifact-copy@1",
    }:
        raise ValueError("seed consumer must select and copy only")
    stage = next(
        x for x in stages.values() if x["operation"]["ref"] == "research-next@1"
    )
    choices = stage["actionGate"]["choices"]
    for alias in actions:
        if choices.get(alias, {}).get("kind") not in (
            "discriminate",
            "falsify",
            "observe",
        ):
            raise ValueError("unavailable verification action")


def _cell(value, domain):
    if type(value) is not dict or len(value) != 1:
        raise ValueError("one forecast cell required")
    if "value" in value:
        if _scalar(value["value"]) not in domain:
            raise ValueError("undeclared outcome")
    elif "unknown" in value or "outside" in value:
        reason = next(iter(value.values()))
        if type(reason) is not str or not reason.strip() or len(reason) > 160:
            raise ValueError("invalid forecast reason")
    else:
        raise ValueError("missing forecast")
    return value


def seed(plan, raw, origins, source):
    """Build the sealed projection from the original material and both exact lists."""
    doc, domains = verify_source(plan, source)
    registry = []
    rows = decode(raw, MAX_STATE_BYTES)
    if type(rows) is not list or len(rows) > 16 or len(origins) != 2:
        raise ValueError("seed collection bound")
    versions, lineage = [], []
    columns = {key: {} for key in validate_menu(plan)}
    for slot, (p, origin) in enumerate(zip(plan["producers"], origins, strict=True), 1):
        start, count = origin["start"], origin["count"]
        if (
            origin["position"] != p["position"]
            or start != len(versions)
            or not 0 <= count <= len(rows) - start
        ):
            raise ValueError("foreign producer position")
        local = {}
        for index, row in enumerate(rows[start : start + count], 1):
            fields(row, "id parent snapshot rule assumptions scope predictions")
            name = _identifier(row["id"])
            parent = row["parent"]
            if name in local or row["snapshot"] != plan["source"]["digest"]:
                raise ValueError("repeated candidate or wrong source")
            short = f"P{slot}_{index}"
            key = short + "@1"
            version = {"key": short, "id": short, "revision": 1}
            item = {
                "key": key,
                "producer": p["position"],
                "rule": _text(row["rule"], 1024),
                "assumptions": _text(row["assumptions"], 512, empty=True),
                "scope": _text(row["scope"], 256),
                "reserve": False,
            }
            depth = 0
            if parent != "":
                if _identifier(parent) not in local:
                    raise ValueError("missing local parent")
                version["parent"], previous = local[parent]
                depth = previous + 1
                if depth > 6:
                    raise ValueError("seed depth")
            local[name] = (short, depth)
            registry.append(version)
            cells = row["predictions"]
            if type(cells) is not dict or set(cells) != set(columns):
                raise ValueError("incomplete seed forecasts")
            for question, column in columns.items():
                column[short] = _cell(cells[question], domains[question])
            versions.append(item)
            lineage.append(
                {"key": key, "localId": name, "position": p["position"], "index": index}
            )
    if len(versions) != len(rows):
        raise ValueError("unassigned row")
    state = {
        "schema": "contractor.research.state.v1",
        "turn": 0,
        "goal": doc["goal"],
        "sourceDigest": "sha256:" + plan["source"]["digest"],
        "history": [],
        "candidates": versions,
        "observations": [],
        "menu": [],
    }
    if registry:
        menu = doc["questions"]
        vocabulary = {
            "goal": doc["goal"],
            "outcomes": {q["id"]: q["outcomes"] for q in menu},
        }
        table = {
            "schema": "contractor.research.table.v1",
            "goal": doc["goal"],
            "registryDigest": "sha256:" + digest(canonical(registry)),
            "vocabularyDigest": "sha256:" + digest(canonical(vocabulary)),
            "rulesDigest": "sha256:" + digest(raw),
            "menuDigest": "sha256:" + digest(canonical(menu)),
            "versions": registry,
            "checks": [dict(q, predictions=columns[q["id"]]) for q in menu],
        }
        encoded_table = canonical(table)
        if len(encoded_table) > MAX_BYTES:
            raise ValueError("frozen table byte limit")
        state["table"] = table
        state["observations"] = [
            {
                "schema": "contractor.research.answer.v1",
                "treeDigest": "sha256:" + digest(encoded_table),
                **row,
            }
            for row in plan["observations"]
        ]
        state["menu"] = [
            {"action": alias, "target": k + "@1"}
            for k in plan["checks"]
            for alias in plan["selector"]["actions"]
        ]
    encoded = canonical(state)
    if len(encoded) > MAX_STATE_BYTES:
        raise ValueError("seed state byte limit")
    return encoded, lineage


def account(log):
    """Retain known charges even if another output or its usage did not arrive."""
    plan = log["plan"]
    shares = {p["position"]: p["tokenAllowance"] for p in plan["producers"]}
    shares["selector"] = 0
    slots = {}
    known = 0
    for name, share in shares.items():
        record = log["runs"].get(name)
        if record is None:
            pending = name in log.get("pending", {})
            slots[name] = {
                "share": share,
                "state": "unresolved" if pending else "not_submitted",
                "tokens": None if pending else 0,
            }
            continue
        tokens = record.get("verifiedTokens")
        if name != "selector" and record.get("attempts"):
            metrics = record["attempts"][0].get("metrics") or {}
            count = metrics.get("totalTokens")
            if (
                metrics.get("reportsComplete") is True
                and type(count) is int
                and count >= 0
            ):
                tokens = count
        slots[name] = {"share": share, "state": record["state"], "tokens": tokens}
        if tokens is not None:
            known += tokens
    return {
        "knownTokens": known,
        "slots": slots,
        "complete": all(s["tokens"] is not None for s in slots.values()),
    }


def verify_free_selection(record):
    # Currency coverage can be unavailable even for a completed zero-token Run.
    cost = record["cost"]
    balance = record.get("balance")
    if (
        cost.get("calls") != "0"
        or cost.get("pending") is not False
        or cost.get("unknownReports") != "0"
        or not isinstance(balance, dict)
        or balance.get("maxTotalTokens") != 0
        or balance.get("spent") != "0"
        or balance.get("held") != 0
        or balance.get("uncertain") is not False
        or balance.get("overrun") is not False
    ):
        raise ValueError("unverified free selector")
