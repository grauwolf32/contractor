"""Campaign capacity and content-free receiver gates; no model or truth grader."""

import datetime
import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path


def campaign_budget(
    *, formal_members, runs_per_member, qualification_runs, reserve_runs
):
    values = (formal_members, runs_per_member, qualification_runs, reserve_runs)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("Nonnegative explicit campaign cardinalities required")
    planned = formal_members * runs_per_member + qualification_runs
    runs = planned + reserve_runs
    if not 1 <= runs <= 4096:
        raise ValueError("Campaign Run budget bound")
    return {
        "plannedRuns": planned,
        "reserveRuns": reserve_runs,
        "runBudget": runs,
        "perRunByteLimit": 128 << 20,
        "perRunSpanLimit": 4096,
        "byteBudget": runs * (128 << 20),
        "fileBudget": runs * 4096,
    }


def inventory_id(root):
    return hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()


def fetch_health(url):
    try:
        response = urllib.request.urlopen(url, timeout=5)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        raw = response.read(4097)
        if len(raw) > 4096:
            raise RuntimeError("Receiver health byte bound")
        document = json.loads(raw)
        if response.status != 200:
            raise RuntimeError("Receiver health unavailable; native dispatch must stop")
        return document


def require_capacity(document, *, inventory, budget, remaining_planned_runs):
    if (
        type(remaining_planned_runs) is not int
        or not 0 <= remaining_planned_runs <= budget["plannedRuns"]
    ):
        raise ValueError("Remaining campaign cardinality")
    if document.get("healthy") is not True or document.get("gapRecorded") is not False:
        raise RuntimeError("Collector gap or unavailable health")
    if document.get("inventoryId") != inventory:
        raise RuntimeError("Wrong campaign trace inventory")
    for key in (
        "runBudget",
        "byteBudget",
        "fileBudget",
        "perRunByteLimit",
        "perRunSpanLimit",
    ):
        if document.get(key) != budget[key]:
            raise RuntimeError("Receiver capacity differs from frozen campaign budget")
    for used, available, maximum in (
        ("runs", "remainingRunSlots", "runBudget"),
        ("spoolBytes", "remainingBytes", "byteBudget"),
        ("files", "remainingFileSlots", "fileBudget"),
    ):
        if (
            any(
                type(document.get(k)) is not int or document[k] < 0
                for k in (used, available, maximum)
            )
            or document[used] + document[available] != document[maximum]
        ):
            raise RuntimeError("Invalid receiver counters")
    if document["remainingRunSlots"] < remaining_planned_runs:
        raise RuntimeError("Insufficient receiver Run capacity before dispatch")
    if document["remainingFileSlots"] < remaining_planned_runs * 4096:
        raise RuntimeError("Insufficient receiver file capacity before dispatch")
    if (
        type(document.get("diskFreeBytes")) is not int
        or document["diskFreeBytes"] < document["remainingBytes"]
    ):
        raise RuntimeError("Insufficient disk for declared remaining trace budget")
    return document


def lease_observation(agent, now):
    stamps = {}
    for key in ("confirmedLeaseUntil", "lastAcceptedHeartbeat"):
        value = agent.get(key)
        try:
            stamps[key] = (
                datetime.datetime.fromisoformat(value)
                if isinstance(value, str)
                else None
            )
        except ValueError:
            stamps[key] = None
    expiry, heartbeat = stamps["confirmedLeaseUntil"], stamps["lastAcceptedHeartbeat"]
    return {
        "instanceId": agent["instanceId"],
        "state": agent["state"],
        "busySlots": agent["busySlots"],
        "leaseEvidenceAvailable": bool(expiry and heartbeat),
        "heartbeatAgeSeconds": (now - heartbeat).total_seconds() if heartbeat else None,
        "leaseRemainingSeconds": (expiry - now).total_seconds() if expiry else None,
    }
