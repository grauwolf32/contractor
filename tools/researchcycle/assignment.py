"""Frozen, finite Run assignment and exact public-API transport.

No background workers, model routing changes or replacement Run attempts.
Only named resources are read. HTTP retries reuse existing mutation keys.
"""

from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import seed_state
from collect import assemble
from documents import MAX_BYTES, bounded, decode, fields, object_pairs
from experiment import canonical, digest

LOG_BYTES = 1024 * 1024
HANDOFF_LIMIT = 2 * MAX_BYTES
HANDOFF = {"namespace": "handoff", "name": "collected"}
JSON_SLOT = {"required": True, "mediaTypes": ["application/json"]}
TERMINAL_TRANSITIONS = {
    "succeeded": {"kind": "succeed"},
    "failed": {"kind": "fail"},
    "interrupted": {"kind": "fail"},
}

TERMINAL = {"succeeded", "failed", "cancelled"}
ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,47}")


def identifier(value):
    if type(value) is not str or not ID.fullmatch(value):
        raise ValueError("invalid assignment identifier")


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("invalid assignment bound")


def workflow_ref(selection):
    identifier(selection["output"])
    if (
        type(selection["workflow"]) is not str
        or not re.fullmatch(r"[a-zA-Z0-9_-]+@[a-zA-Z0-9_.-]+", selection["workflow"])
        or type(selection["contractDigest"]) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", selection["contractDigest"])
    ):
        raise ValueError("Workflow selection")


def validate(plan):
    fields(
        plan,
        "schema id projectId source purpose mode deadline pollLimit requestAttempts tokenBudget measurementReserve producers observations checks selector reader",
    )
    if (
        plan["schema"] != "research.assignment.v1"
        or plan["purpose"] not in {"generation", "selection", "seed"}
        or plan["mode"] not in {"serial", "concurrent"}
    ):
        raise ValueError("assignment mode")
    identifier(plan["id"])
    if type(plan["projectId"]) is not str or not plan["projectId"]:
        raise ValueError("project identity")
    fields(plan["source"], "ref digest")
    fields(plan["source"]["ref"], "namespace name revision")
    if any(type(v) is not str or not v for v in plan["source"]["ref"].values()) or (
        type(plan["source"]["digest"]) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", plan["source"]["digest"])
    ):
        raise ValueError("snapshot pin")
    integer(plan["deadline"], 1, 9999999999)
    integer(plan["pollLimit"], 1, 3600)
    integer(plan["requestAttempts"], 1, 3)
    integer(plan["tokenBudget"], 1, 100000000)
    integer(plan["measurementReserve"], 0, plan["tokenBudget"])
    if type(plan["producers"]) is not list or not 1 <= len(plan["producers"]) <= 2:
        raise ValueError("producer bound")
    slots, positions = [], []
    budget = plan["measurementReserve"]
    for p in plan["producers"]:
        fields(
            p, "position workflow contractDigest role tokenAllowance output candidates"
        )
        identifier(p["position"])
        if p["position"] in {"selector", "reader"}:
            raise ValueError("reserved producer position")
        workflow_ref(p)
        if type(p["candidates"]) is not list:
            raise ValueError("candidate positions")
        for key in p["candidates"]:
            identifier(key)
        positions.extend(p["candidates"])
        slots.append(p["position"])
        integer(p["tokenAllowance"], 1, plan["tokenBudget"])
        budget += p["tokenAllowance"]
        if type(p["role"]) is not str or not 1 <= len(p["role"]) <= 512:
            raise ValueError("producer selection")
    if plan["reader"] is not None:
        fields(plan["reader"], "workflow contractDigest tokenAllowance output")
        workflow_ref(plan["reader"])
        integer(plan["reader"]["tokenAllowance"], 1, plan["tokenBudget"])
        budget += plan["reader"]["tokenAllowance"]
        if plan["selector"] is not None:
            raise ValueError("choose the reader or direct selector")
    if budget > plan["tokenBudget"] or len(set(slots)) != len(slots):
        raise ValueError("duplicated allowance or position")
    if type(plan["checks"]) is not list or type(plan["observations"]) is not list:
        raise ValueError("menu arrays")
    if plan["purpose"] == "seed":
        if (
            len(slots) != 2
            or positions
            or plan["reader"] is not None
            or plan["selector"] is None
            or plan["measurementReserve"]
        ):
            raise ValueError("two generation slots and a free selector required")
        fields(plan["selector"], "workflow contractDigest output actions")
        actions = plan["selector"]["actions"]
        if (
            type(actions) is not list
            or not 1 <= len(actions) <= 8
            or any(type(a) is not str or not a for a in actions)
            or len(set(actions)) != len(actions)
            or len(actions) * len(plan["checks"]) > 64
        ):
            raise ValueError("invalid action menu")
        workflow_ref(plan["selector"])
        seed_state.validate_menu(plan)
    elif plan["purpose"] == "generation":
        if (
            positions
            or plan["checks"]
            or plan["observations"]
            or plan["selector"] is not None
            or plan["measurementReserve"]
        ):
            raise ValueError("generation does not select or measure")
    else:
        if len(positions) != 2 or len(set(positions)) != 2:
            raise ValueError("two fixed candidate positions")
        if (
            type(plan["checks"]) is not list
            or len(plan["checks"]) > 16
            or type(plan["observations"]) is not list
            or len(plan["observations"]) > 8
        ):
            raise ValueError("menu bound")
        keys = list(plan["checks"])
        for row in plan["observations"]:
            fields(row, "id observed")
            integer(row["observed"], 0, 1000000)
            keys.append(row["id"])
        for key in keys:
            identifier(key)
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate observation or check")
        if plan["selector"] is not None:
            fields(plan["selector"], "workflow contractDigest output")
            workflow_ref(plan["selector"])
        elif plan["reader"] is None:
            raise ValueError("selection needs a consumer")
        if plan["measurementReserve"] == 0:
            raise ValueError("missing measurement reserve")
    return plan


class AssignmentError(ValueError):
    """Fixed driver diagnostics that do not interpolate external text."""


def _invalid_constant(_):
    raise AssignmentError("invalid JSON number")


def checked_collection(item):
    """Treat the original UTF-8 bytes as authoritative, including number spelling."""
    fields(item, "text digest size")
    if type(item["text"]) is not str:
        raise AssignmentError("invalid collection")
    raw = item["text"].encode()
    if (
        len(raw) > HANDOFF_LIMIT
        or type(item["size"]) is not int
        or item["size"] != len(raw)
        or item["digest"] != digest(raw)
    ):
        raise AssignmentError("collected identity mismatch")
    try:
        doc = json.loads(
            item["text"],
            object_pairs_hook=object_pairs,
            parse_int=str,
            parse_float=str,
            parse_constant=_invalid_constant,
        )
    except RecursionError as exc:
        raise AssignmentError("invalid collection") from exc
    if type(doc) not in (dict, list):
        raise AssignmentError("invalid collection")
    return raw


def verify_handoff(wf, kind, seeded):
    """Check the resolved first Stage and the exact binding its successor reads."""
    stages = wf["stages"]
    entry = stages["handoff"]
    following = entry["on"]["succeeded"]["nextStage"]
    stage = stages[following]
    if (
        wf["entryStage"] != "handoff"
        or wf["parameters"] != {"collected": {"required": True}}
        or wf["inputs"] != ({"source": JSON_SLOT} if seeded else {})
        or entry["operation"]
        != {
            "ref": "parameter-to-artifact@1",
            "arguments": {"collected": {"source": "parameter", "name": "collected"}},
        }
        or entry["contextArtifacts"] != {}
        or entry["resultArtifacts"] != {"collected": {**JSON_SLOT, "from": HANDOFF}}
        or entry["workflowOutputs"] != {}
        or entry["agents"] != {}
        or entry["session"] != "isolated"
        or entry["on"]
        != dict(
            TERMINAL_TRANSITIONS, succeeded={"kind": "next", "nextStage": following}
        )
        or "actionGate" in entry
        or "resultGate" in entry
    ):
        raise AssignmentError("invalid research input prelude")
    if seeded:
        return stage
    alias = "collected" if kind == "reader" else "proposals"
    if (
        len(stages) != 2
        or stage["contextArtifacts"] != {alias: {**HANDOFF, "required": True}}
        or stage["on"] != TERMINAL_TRANSITIONS
    ):
        raise AssignmentError("invalid handoff consumer")
    return stage


def segment(value):
    return urllib.parse.quote(value, safe="")


class HTTPFailure(RuntimeError):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status = status


class API:
    def __init__(self, base, token):
        parsed = urllib.parse.urlsplit(base)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.query
            or parsed.fragment
            or parsed.username
        ):
            raise ValueError("API base URL")
        self.base, self.token = base.rstrip("/"), token

        # Never forward credentials through a redirect.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        self.opener = urllib.request.build_opener(NoRedirect())

    def request(
        self, method, path, body=None, headers=None, limit=2 * 1024 * 1024, timeout=10
    ):
        request = urllib.request.Request(
            self.base + path,
            data=body,
            method=method,
            headers={"Authorization": "Bearer " + self.token, **(headers or {})},
        )
        try:
            with self.opener.open(request, timeout=timeout) as response:
                length = response.headers.get("Content-Length")
                if length is not None and int(length) > limit:
                    raise ValueError("response byte limit")
                raw = response.read(limit + 1)
                if len(raw) > limit:
                    raise ValueError("response byte limit")
                return raw, response.headers
        except urllib.error.HTTPError as exc:
            exc.close()
            raise HTTPFailure(exc.code) from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            raise HTTPFailure(0) from exc


class Assignment:
    def __init__(self, plan, directory, api, *, now=time.time, sleep=time.sleep):
        self.plan = validate(plan)
        self.directory, self.api, self.now, self.sleep = (
            Path(directory),
            api,
            now,
            sleep,
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "assignment.json"
        if self.path.exists():
            self.log = decode(bounded(self.path, LOG_BYTES), LOG_BYTES)
            if canonical(self.log["plan"]) != canonical(plan):
                raise AssignmentError("changed assignment on replay")
            if "collected" in self.log:
                checked_collection(self.log["collected"])
        else:
            self.log = {
                "plan": plan,
                "state": "open",
                "runs": {},
                "mutations": {},
                "polls": 0,
            }
            self.save()

    def save(self):
        if self.plan["purpose"] == "seed":
            self.log["usage"] = seed_state.account(self.log)
        raw = canonical(self.log)
        if len(raw) > LOG_BYTES:
            raise AssignmentError("assignment log limit")
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(self.path)

    def call(
        self,
        method,
        path,
        body=None,
        *,
        key=None,
        limit=2 * 1024 * 1024,
        closing=False,
        headers=None,
    ):
        for attempt in range(self.plan["requestAttempts"]):
            remaining = self.plan["deadline"] - self.now()
            if not closing and remaining <= 0:
                raise TimeoutError("assignment deadline")
            if key:
                record = self.log["mutations"].setdefault(
                    key, {"digest": digest(body or b""), "attempts": 0}
                )
                if (
                    record["digest"] != digest(body or b"")
                    or record["attempts"] >= self.plan["requestAttempts"]
                ):
                    raise AssignmentError("mutation retry budget or changed request")
                record["attempts"] += 1
                self.save()  # Persist the key before any ambiguous mutation.
            try:
                return self.api.request(
                    method,
                    path,
                    body,
                    headers or {},
                    limit,
                    max(0.05, min(10, remaining)) if not closing else 2,
                )
            except HTTPFailure as exc:
                if (
                    exc.status not in {0, 429, 502, 503, 504}
                    or attempt + 1 == self.plan["requestAttempts"]
                ):
                    raise
                self.sleep(min(2**attempt, max(0, remaining)))
        raise RuntimeError("unreachable retry exit")

    def json(self, method, path, value=None, **kwargs):
        headers = {"Content-Type": "application/json"}
        if kwargs.get("key"):
            headers["Idempotency-Key"] = kwargs["key"]
        raw, _ = self.call(
            method,
            path,
            None if value is None else canonical(value),
            headers=headers,
            **kwargs,
        )
        return decode(raw, 2 * 1024 * 1024)

    def read_artifact(self, scope, ref, limit, media="application/json"):
        fields(ref, "namespace name revision")
        if not ref["revision"]:
            raise AssignmentError("missing exact revision")
        base = (
            f"/v1/{scope}/artifacts/{segment(ref['namespace'])}/{segment(ref['name'])}"
        )
        query = "?revision=" + segment(ref["revision"])
        metadata = self.json("GET", base + "/metadata" + query)
        if (
            metadata["artifact"] != ref
            or metadata["mediaType"] != media
            or type(metadata["size"]) is not int
            or not 0 <= metadata["size"] <= limit
        ):
            raise AssignmentError("artifact descriptor mismatch")
        raw, headers = self.call("GET", base + query, limit=limit)
        if (
            len(raw) != metadata["size"]
            or headers.get("Content-Type", "").split(";")[0] != media
        ):
            raise AssignmentError("artifact byte mismatch")
        return raw

    def preflight(self):
        source = self.plan["source"]
        raw = self.read_artifact(
            "projects/" + segment(self.plan["projectId"]), source["ref"], MAX_BYTES
        )
        if digest(raw) != source["digest"]:
            raise AssignmentError("source digest mismatch")
        if self.plan["purpose"] == "seed":
            seed_state.verify_source(self.plan, raw)
        selections = [("producer", p) for p in self.plan["producers"]]
        selections.extend(
            (kind, self.plan[kind])
            for kind in ("selector", "reader")
            if self.plan[kind]
        )
        for kind, selection in selections:
            name, version = selection["workflow"].split("@")
            wf = self.json(
                "GET", f"/v1/workflows/{segment(name)}/versions/{segment(version)}"
            )
            if digest(canonical(wf)) != selection["contractDigest"]:
                raise AssignmentError("changed or unsupported Workflow")
            if selection["output"] not in wf["outputs"] or any(
                slot.get("projectMaterial", False) is not False
                for slot in wf["outputs"].values()
            ):
                raise AssignmentError("assignment requires Run-only outputs")
            if kind == "producer":
                if len(wf["stages"]) != 1:
                    raise AssignmentError("changed or unsupported Workflow")
                stage = wf["stages"][wf["entryStage"]]
            else:
                seeded = self.plan["purpose"] == "seed"
                stage = verify_handoff(wf, kind, seeded)
                if seeded:
                    seed_state.verify_consumer(wf, selection["actions"], stage)
                    continue
                if kind == "selector":
                    if stage.get("operation", {}).get("ref") != "select-check@1":
                        raise AssignmentError("selector must be model-free")
                    continue
            if (
                stage.get("planner") != {"plannerId": "passthrough", "version": "1"}
                or len(stage["agents"]) != 1
                or stage["session"] != "isolated"
            ):
                raise AssignmentError(
                    "producer must be one isolated passthrough Worker"
                )
            if (
                stage["on"]["succeeded"] != {"kind": "succeed"}
                or stage["on"]["failed"] != {"kind": "fail"}
                or stage["on"]["interrupted"] != {"kind": "fail"}
            ):
                raise AssignmentError(
                    "producer retries must remain inside its frozen allowance"
                )
            policy = next(iter(stage["executionConfig"]["agents"].values()))[
                "modelPolicy"
            ]
            resource = self.json(
                "GET",
                f"/v1/configurations/model-policies/{segment(policy['policyId'])}/versions/{segment(policy['version'])}",
            )
            cap = resource["body"].get("maxTotalTokens")
            if (
                resource["ref"]["digest"] != policy["digest"]
                or type(cap) is not int
                or cap > selection["tokenAllowance"]
            ):
                raise AssignmentError(
                    "configured producer budget exceeds its reserved share"
                )
        self.log["preflight"] = True
        self.save()

    def submit(self, position, selection):
        if position in self.log["runs"]:
            return
        consumer = position in {"selector", "reader"}
        request = {
            "workflow": selection["workflow"],
            "artifacts": {},
            "labels": {
                "research-assignment": self.plan["id"],
                "research-position": position,
            },
        }
        if not consumer or self.plan["purpose"] == "seed":
            request["artifacts"]["source"] = self.plan["source"]["ref"]
        if not consumer:
            request["parameters"] = {
                "assignment": self.plan["id"],
                "snapshot": self.plan["source"]["digest"],
                "role": selection["role"],
                "positions": "-".join(selection["candidates"]),
            }
        # The exact consumer parameter lives once in collected. The mutation
        # digest covers the complete wire request, including that parameter.
        wire = request
        if consumer:
            raw = checked_collection(self.log["collected"])
            wire = dict(request, parameters={"collected": raw.decode()})
        key = self.plan["id"] + "-" + position
        pending = {"key": key, "request": request}
        if self.log.setdefault("pending", {}).setdefault(position, pending) != pending:
            raise AssignmentError("changed pending request")
        self.save()
        response = self.json(
            "POST",
            f"/v1/projects/{segment(self.plan['projectId'])}/runs",
            wire,
            key=key,
        )
        self.log["runs"][position] = {
            "runId": response["runId"],
            "request": request,
            "outputSlot": selection["output"],
            "submittedAt": self.now(),
            "state": response["state"],
        }
        del self.log["pending"][position]
        self.save()

    def refresh(self, position, *, closing=False):
        record = self.log["runs"][position]
        status = self.json(
            "GET", "/v1/runs/" + segment(record["runId"]), closing=closing
        )
        if (
            status["runId"] != record["runId"]
            or status.get("projectId") != self.plan["projectId"]
            or status["labels"] != record["request"]["labels"]
        ):
            raise AssignmentError("Run ownership mismatch")
        if status.get("workflow") != record["request"]["workflow"]:
            raise AssignmentError("Run Workflow mismatch")
        seeded = position == "selector" and self.plan["purpose"] == "seed"
        consumer = position in {"selector", "reader"}
        inputs = status.get("inputs") or {}
        if (
            not closing
            and (not consumer or seeded)
            and not record.get("sourceVerified")
            and inputs.get("source")
        ):
            raw = self.read_artifact(
                "runs/" + segment(record["runId"]), inputs["source"], MAX_BYTES
            )
            if digest(raw) != self.plan["source"]["digest"]:
                raise AssignmentError("Run snapshot mismatch")
            if seeded:
                seed_state.verify_source(self.plan, raw)
            record["sourceVerified"] = True
            record["original" if seeded else "input"] = inputs["source"]
        attempts = status["attempts"]
        if len(attempts) > (17 if seeded else 2 if consumer else 1) or (
            consumer
            and (
                any(a.get("attempt") != 1 for a in attempts)
                or len({a["stage"] for a in attempts}) != len(attempts)
            )
        ):
            raise AssignmentError("unexpected Run retry")
        record.update(
            {
                k: status.get(k)
                for k in ("state", "createdAt", "startedAt", "finishedAt")
            }
        )
        record["attempts"] = [
            {
                k: a.get(k)
                for k in (
                    "stageExecutionId",
                    "stage",
                    "state",
                    "createdAt",
                    "plannerStartedAt",
                    "terminalAt",
                    "metrics",
                )
            }
            for a in status["attempts"]
        ]
        # A termination message may quote a parameter or an external document.
        for saved, attempt in zip(record["attempts"], attempts, strict=True):
            if termination := attempt.get("termination"):
                saved["termination"] = {
                    k: termination.get(k)
                    for k in ("outcome", "code", "retryable", "phase", "occurredAt")
                }
        if status["state"] in TERMINAL:
            try:
                cost = self.json(
                    "GET",
                    "/v1/runs/" + segment(record["runId"]) + "/llm-cost",
                    closing=closing,
                )
                record["cost"] = {
                    k: cost.get(k)
                    for k in (
                        "amount",
                        "basis",
                        "coverage",
                        "calls",
                        "pricedCalls",
                        "unknownReports",
                        "pending",
                    )
                }
                if seeded:
                    record["balance"] = cost.get("tokenBudget")
            except (HTTPFailure, TimeoutError):
                record["cost"] = {"coverage": "unavailable"}
        self.save()
        if self.log["state"] != "open" or closing:
            return
        if status["state"] == "succeeded" and "output" not in record:
            if (not consumer or seeded) and not record.get("sourceVerified"):
                raise AssignmentError("missing Run snapshot")
            if consumer:
                if set(inputs) != ({"source"} if seeded else set()):
                    raise AssignmentError("unexpected consumer inputs")
                self.verify_input(record, attempts)
            ref = status["outputs"].get(record["outputSlot"])
            if ref is None:
                raise AssignmentError("missing producer output")
            raw = self.read_artifact(
                "runs/" + segment(record["runId"]),
                ref,
                1024 * 1024 if position == "reader" else MAX_BYTES,
                "text/markdown" if position == "reader" else "application/json",
            )
            record["output"] = {
                "ref": ref,
                "digest": digest(raw),
                "size": len(raw),
                **({} if position == "reader" else {"text": raw.decode("utf-8")}),
            }
            self.save()
        elif status["state"] in TERMINAL - {"succeeded"}:
            raise AssignmentError("delivery failure")

    def verify_input(self, record, attempts):
        if len(attempts) < 2:
            raise AssignmentError("incomplete consumer")
        handoff = [a for a in attempts if a["stage"] == "handoff"]
        if len(handoff) != 1 or handoff[0]["state"] != "succeeded":
            raise AssignmentError("missing research input")
        metrics = handoff[0].get("metrics") or {}
        if metrics.get("modelCalls", 0) or metrics.get("totalTokens", 0):
            raise AssignmentError("charged research input")
        refs = handoff[0]["result"]["artifacts"]
        fields(refs, "collected")
        ref = refs["collected"]
        if ref["namespace"] != HANDOFF["namespace"] or ref["name"] != HANDOFF["name"]:
            raise AssignmentError("wrong research input binding")
        actual = self.read_artifact(
            "runs/" + segment(record["runId"]), ref, HANDOFF_LIMIT
        )
        if actual != checked_collection(self.log["collected"]):
            raise AssignmentError("changed Run handoff")
        record["input"] = ref

    def close(self, reason):
        self.log["state"] = reason
        if self.log.get("consumerState") == "open":
            self.log["consumerState"] = reason
        # Stop accepting output and record the cleanup obligation atomically.
        self.log["closing"] = True
        self.log["unresolved"] = self.unfinished_runs()
        self.save()
        self.finish_close()

    def unfinished_runs(self):
        return [
            record["runId"]
            for record in self.log["runs"].values()
            if record["state"] not in TERMINAL
        ]

    def finish_close(self):
        for position, record in self.log["runs"].items():
            if record["state"] in TERMINAL:
                continue
            key = self.plan["id"] + "-cancel-" + position
            try:
                if key in self.log["mutations"]:
                    # The prior cancellation may already have taken effect.
                    self.refresh(position, closing=True)
                    if record["state"] in TERMINAL:
                        continue
                if record["state"] != "cancelling":
                    self.json(
                        "POST",
                        "/v1/runs/" + segment(record["runId"]) + "/cancel",
                        {},
                        key=key,
                        closing=True,
                    )
                for _ in range(10):
                    self.refresh(position, closing=True)
                    if record["state"] in TERMINAL:
                        break
                    self.sleep(0.2)
            except (HTTPFailure, TimeoutError, ValueError):
                pass
        self.log["unresolved"] = self.unfinished_runs()
        del self.log["closing"]
        self.save()

    def check_allowance(self, position, allowance):
        record = self.log["runs"][position]
        workers = [
            a
            for a in record["attempts"]
            if position != "reader" or a["stage"] != "handoff"
        ]
        metrics = workers[0].get("metrics") if len(workers) == 1 else None
        if (
            metrics is None
            or metrics["reportsComplete"] is not True
            or type(metrics["totalTokens"]) is not int
            or not 0 <= metrics["totalTokens"] <= allowance
        ):
            raise AssignmentError("unverified or exceeded branch token allowance")

    def collect(self):
        deliveries = {}
        for p in self.plan["producers"]:
            self.check_allowance(p["position"], p["tokenAllowance"])
            record = self.log["runs"][p["position"]]
            out = record["output"]
            deliveries[p["position"]] = {
                "runId": record["runId"],
                "revision": out["ref"]["revision"],
                "digest": out["digest"],
                "raw": out["text"].encode(),
            }
        seeded = self.plan["purpose"] == "seed"
        generation = dict(self.plan, purpose="generation") if seeded else self.plan
        raw, lineage = assemble(generation, deliveries)
        self.log["lineage"] = lineage
        empty = raw == b"[]"
        if seeded:
            source = self.read_artifact(
                "projects/" + segment(self.plan["projectId"]),
                self.plan["source"]["ref"],
                MAX_BYTES,
            )
            raw, self.log["versions"] = seed_state.seed(self.plan, raw, lineage, source)
            self.log["candidateState"] = "empty_pool" if empty else "available"
        if raw is None:
            self.log["collectionState"] = "insufficient_candidates"
        else:
            item = {"text": raw.decode(), "digest": digest(raw), "size": len(raw)}
            checked_collection(item)
            if self.log.setdefault("collected", item) != item:
                raise AssignmentError("changed collected input")
            self.log["collectionState"] = "empty_pool" if empty else "complete"
        # Delivery bytes are only needed while assembling. Retain the exact
        # producer references, digests and sizes alongside the collected text.
        for producer in self.plan["producers"]:
            del self.log["runs"][producer["position"]]["output"]["text"]
        self.save()

    def run(self):
        if self.log["state"] != "open":
            if self.log.get("closing"):
                self.finish_close()
            return self.log
        try:
            if not self.log.get("preflight"):
                self.preflight()
            while self.log["polls"] < self.plan["pollLimit"]:
                if self.now() >= self.plan["deadline"]:
                    raise TimeoutError("assignment deadline")
                self.log["polls"] += 1
                self.save()
                for p in self.plan["producers"]:
                    self.submit(p["position"], p)
                    if (
                        self.plan["mode"] == "serial"
                        and self.log["runs"][p["position"]]["state"] != "succeeded"
                    ):
                        break
                for position in list(self.log["runs"]):
                    if "output" not in self.log["runs"][position]:
                        self.refresh(position)
                if all(
                    "output" in self.log["runs"].get(p["position"], {})
                    for p in self.plan["producers"]
                ):
                    if "collectionState" not in self.log:
                        self.collect()
                    state = self.log["collectionState"]
                    consumer = (
                        "reader"
                        if self.plan["reader"]
                        else "selector"
                        if self.plan["selector"]
                        else None
                    )
                    if state != "complete" or consumer is None:
                        self.log["state"] = state
                    else:
                        self.log["consumerState"] = "open"
                        # A new consumer is first refreshed on the next poll.
                        if (
                            consumer not in self.log["runs"]
                            and self.log["polls"] >= self.plan["pollLimit"]
                        ):
                            raise TimeoutError("assignment polling bound")
                        self.submit(consumer, self.plan[consumer])
                        if "output" in self.log["runs"][consumer]:
                            if consumer == "reader":
                                self.check_allowance(
                                    consumer, self.plan[consumer]["tokenAllowance"]
                                )
                            if self.plan["purpose"] == "seed":
                                record = self.log["runs"][consumer]
                                seed_state.verify_free_selection(record)
                                record["verifiedTokens"] = 0
                            self.log["consumerState"] = "complete"
                            self.log["state"] = "complete"
                    self.save()
                    if self.log["state"] != "open":
                        return self.log
                self.sleep(0.2)
            raise TimeoutError("assignment polling bound")
        except (
            HTTPFailure,
            ValueError,
            TimeoutError,
            KeyError,
            TypeError,
            KeyboardInterrupt,
        ) as exc:
            # Arbitrary transport, decoding or lookup errors can include the
            # entire submitted parameter. Keep only fixed driver diagnostics.
            self.log["failure"] = type(exc).__name__
            if isinstance(exc, (AssignmentError, HTTPFailure)) or (
                isinstance(exc, TimeoutError)
                and str(exc) in ("assignment deadline", "assignment polling bound")
            ):
                self.log["failureDetail"] = str(exc)
            else:
                self.log["failureDetail"] = "assignment interrupted or invalid data"
            self.close("cancelled" if isinstance(exc, KeyboardInterrupt) else "failed")
            return self.log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--url", required=True)
    args = parser.parse_args()
    plan = decode(bounded(args.plan, 65536), 65536)
    args.directory.mkdir(parents=True, exist_ok=True)
    with (args.directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log = Assignment(
            plan, args.directory, API(args.url, os.environ["CONTRACTOR_TOKEN"])
        ).run()
    print(log["state"])
    return (
        0
        if log["state"] in {"complete", "empty_pool", "insufficient_candidates"}
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
