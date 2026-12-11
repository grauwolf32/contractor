"""Read-only native campaign observer; dispatch belongs to the explicit launcher.

A cold observer restores exact member -> Audit -> Task attempt -> Run identities
before estimating remaining trace demand. Unknown reads never become zero work.
No observer exception is authority to start, retry, pause or cancel an experiment.
The launcher may stop dispatch only on a returned, confirmed capacity violation.
"""

import json
from pathlib import Path

from receiver_health import require_capacity

TERMINAL = frozenset(("finished", "cancelled"))


def terminal_current(experiment):
    return experiment["state"] in TERMINAL and experiment["freshness"] == "current"


class Observer:
    def __init__(self, protocol, *, get, page, health, received_ids):
        self.protocol = protocol
        self.get, self.page = get, page
        self.health, self.received_ids = health, received_ids
        self.endpoint = "/v1/eval-experiments/" + protocol["experimentId"]
        self.pins = {m["memberId"]: m for m in protocol["memberPins"]}
        if len(self.pins) != protocol["members"] or not 1 <= len(self.pins) <= 8:
            raise ValueError("Exact bounded member pins required")
        self.limit = protocol["auditLimits"]["max_submitted_runs"]
        if self.limit != 60 or protocol["auditLimits"]["max_attempts"] != 1:
            raise ValueError("Frozen campaign bounds differ")
        self.settled_audits = {}
        self.known_runs = set()

    def progress(self):
        experiment = self.get(self.endpoint)
        if experiment["planSha256"] != self.protocol["planSha256"]:
            raise ValueError("Native plan differs from frozen protocol")
        members = self.page(self.endpoint + "/members")
        if len(members) != len(self.pins):
            raise ValueError("Native membership cardinality changed")
        seen, runs, audits = set(), set(), []
        released = True
        for member in members:
            pin = member["member"]
            mid = pin["memberId"]
            if mid in seen or mid not in self.pins or pin != self.pins[mid]:
                raise ValueError("Native member identity differs")
            seen.add(mid)
            execution = member.get("execution") or {}
            ref = execution.get("ref")
            if not ref:
                if execution.get("state") != "not_submitted":
                    raise ValueError("Missing native execution is not unsubmitted")
                continue
            if ref["kind"] != "audit":
                raise ValueError("Expected Audit execution")
            aid = ref["id"]
            if aid in audits:
                raise ValueError("Duplicate Audit attribution")
            audits.append(aid)
            if aid in self.settled_audits:
                audit_runs = self.settled_audits[aid]
            else:
                audit = self.get("/v1/audits/" + aid)
                tasks = self.page("/v1/audits/" + aid + "/tasks")
                if len(tasks) > self.limit:
                    raise ValueError("Frozen Task cap exceeded")
                tids, audit_runs = set(), set()
                for task in tasks:
                    tid = task["document"]["task_id"]
                    if tid in tids:
                        raise ValueError("Duplicate Task identity")
                    tids.add(tid)
                    attempts = self.page(f"/v1/audits/{aid}/tasks/{tid}/attempts")
                    if len(attempts) > 1:
                        raise ValueError("Frozen attempt cap exceeded")
                    for attempt in attempts:
                        rid = attempt.get("run_id")
                        if not rid:
                            continue
                        if rid in audit_runs:
                            raise ValueError("Duplicate Run attribution")
                        audit_runs.add(rid)
                settled = (
                    audit["state"] in ("completed", "failed", "cancelled")
                    and audit["holdState"] == "released"
                )
                # A nonterminal observation may race appends; only retain a final
                # collection when both reads bracket it with terminal/released state.
                if settled:
                    after = self.get("/v1/audits/" + aid)
                    settled = (
                        after["state"] == audit["state"]
                        and after["holdState"] == "released"
                    )
                if settled:
                    self.settled_audits[aid] = audit_runs
                else:
                    released = False
            if runs & audit_runs:
                raise ValueError("Run shared across member Audits")
            runs.update(audit_runs)
        if not self.known_runs <= runs:
            raise ValueError("Original native Run history disappeared")
        self.known_runs = runs
        return experiment, members, runs, released

    def observe(self):
        experiment, members, runs, released = self.progress()
        terminal = terminal_current(experiment) and released
        # Terminal cancellation must be collectable even after receiver exhaustion.
        if terminal:
            return {
                "experiment": experiment,
                "members": members,
                "runIds": sorted(runs),
                "terminal": True,
                "remainingPlannedRuns": 0,
                "capacity": "not_needed",
            }
        health = self.health()
        received = set(self.received_ids())
        # Unreceived native Runs still need a slot. Other campaigns and
        # qualification are never credited against this campaign's work.
        retained = runs & received
        remaining = len(self.pins) * self.limit - len(retained)
        proof = self.protocol["receiverReadiness"]
        if (
            type(health.get("healthy")) is not bool
            or type(health.get("gapRecorded")) is not bool
        ):
            raise ValueError("Unknown receiver health flags")
        require_capacity(
            health | {"healthy": True, "gapRecorded": False},
            inventory=proof["receiverInventoryId"],
            budget=proof["receiverBudget"],
            remaining_planned_runs=0,
        )
        # Only internally consistent, frozen and healthy counters can prove a
        # shortage. I/O, malformed metadata and identity failures raise, without
        # any command to the native controller.
        enough = (
            health["remainingRunSlots"] >= remaining
            and health["remainingFileSlots"] >= remaining * 4096
            and health["remainingBytes"]
            >= remaining * proof["receiverBudget"]["perRunByteLimit"]
        )
        return {
            "experiment": experiment,
            "members": members,
            "runIds": sorted(runs),
            "terminal": False,
            "retainedRunCount": len(retained),
            "remainingPlannedRuns": remaining,
            "receiverHealth": health,
            "capacity": (
                "gap"
                if health["gapRecorded"] or not health["healthy"]
                else "available"
                if enough
                else "exhausted"
            ),
        }


def append_observation(path, sample):
    """Atomic bounded history, including across observer process replacement."""
    path = Path(path)
    if path.exists():
        if path.stat().st_size > 32 << 20:
            raise ValueError("Observation history byte bound")
        document = json.loads(path.read_text())
    else:
        document = {"samples": []}
    samples = document["samples"]
    if not isinstance(samples, list) or len(samples) >= 8192:
        raise ValueError("Observation history count bound")
    samples.append(sample)
    raw = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    if len(raw.encode()) > 32 << 20:
        raise ValueError("Observation history byte bound")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(raw)
    temporary.chmod(0o600)
    temporary.replace(path)
