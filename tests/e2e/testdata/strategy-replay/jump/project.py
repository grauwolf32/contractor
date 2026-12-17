"""Ordinary Project operations. A submission journal is local to one study."""

from __future__ import annotations

import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote

from kit.contract import require

from .cycle import store
from .runner import decode, encode, sha

TRANSIENT = (408, 429, 500, 502, 503, 504)


class Project:
    def __init__(self, call, project, prefix, root, *, options=None, inspect=None):
        self.call = call
        self.project = project
        self.path = "projects/" + project
        self.prefix = prefix
        self.root = root
        self.options = options
        self.inspect = inspect

    def request(self, *args, **kwargs):
        # Only GET, conditional PUT and Run creation with the same key.
        for n in range(3):
            wait = 1 << n
            try:
                return self.call(*args, **kwargs)
            except HTTPError as e:
                if n == 2 or e.code not in TRANSIENT:
                    raise
                if value := e.headers.get("Retry-After"):
                    require(value.isdigit() and int(value) <= 30, "long backoff")
                    wait = max(wait, int(value))
            except (TimeoutError, ConnectionError, URLError):
                if n == 2:
                    raise
            time.sleep(wait)
        raise RuntimeError("unreachable")

    def upload(self, key, data):
        path = self.path + "/artifacts/study/" + key
        try:
            meta = self.request(
                path,
                "PUT",
                data,
                {"Content-Type": "application/zip", "If-None-Match": "*"},
            )
        except HTTPError as e:
            if e.code not in (409, 412):
                raise
            meta = self.request(path + "/metadata")
        ref = meta["artifact"]
        require(
            meta["size"] == len(data)
            and meta["mediaType"] == "application/zip"
            and ref["name"] == key
            and ref["namespace"] == "study"
            and ref["revision"]
            and self.request(
                path + "?revision=" + quote(ref["revision"]), raw=True, limit=len(data)
            )
            == data,
            "ambiguous or stale Project binding",
        )
        return ref

    def __call__(self, role, key, data):
        key = self.prefix + "-" + key.lower()
        ref = self.upload(key, data)
        workflow = f"jump-{role}@1"
        body = {"workflow": workflow, "artifacts": {"packet": ref}, "parameters": {}}
        if self.options:
            body.update(self.options(workflow))
        store(self.root / (key + "-intent.json"), encode(body))
        run = self.request(self.path + "/runs", "POST", body, {"Idempotency-Key": key})
        rid = run["runId"]
        store(self.root / (key + "-admission.json"), encode({"runId": rid}))
        path = "runs/" + rid
        for _ in range(901):
            run = self.request(path)
            if run["state"] in ("succeeded", "failed", "cancelled", "interrupted"):
                break
            time.sleep(2)
        require(
            run["projectId"] == self.project and run["workflow"] == workflow,
            "changed assignment",
        )
        cost = self.request(path + "/llm-cost")
        receipt = {
            "runId": rid,
            "state": run["state"],
            "input": ref,
            "inputDigest": sha(data),
            "workflow": workflow,
            "createdAt": run["createdAt"],
            "finishedAt": run.get("finishedAt"),
            "cost": {
                k: cost.get(k)
                for k in ("amount", "currency", "calls", "pricedCalls", "coverage")
            },
            "attempts": [
                {
                    "id": a["stageExecutionId"],
                    "state": a["state"],
                    "metrics": a.get("metrics"),
                    "reason": a.get("termination", {}).get("code"),
                }
                for a in run["attempts"]
            ],
        }
        store(self.root / (key + "-native.json"), encode(receipt))
        if self.inspect:
            self.inspect(key, run, cost)
        require(
            run["state"] == "succeeded" and len(run["attempts"]) == 1, "incomplete Run"
        )
        stage = run["attempts"][0]
        slot = "candidate" if role == "author" else "decision"
        source = stage["result"]["artifacts"][slot]
        output = run["outputs"][slot]
        require(
            stage["stage"] == role
            and stage["state"] == "succeeded"
            and source["revision"]
            and output["revision"]
            and output["namespace"] == "outputs"
            and output["name"] == slot,
            "missing output identity",
        )
        url = path + "/artifacts/outputs/" + slot
        rev = "?revision=" + quote(output["revision"])
        links = self.request(url + "/lineage" + rev + "&limit=100")
        require(
            not links["page"]["hasMore"]
            and any(
                e["kind"] == "output_bind"
                and e["source"] == source
                and e["target"] == output
                for e in links["items"]
            ),
            "unverified output",
        )
        raw = self.request(
            url + rev, raw=True, limit=(131072 if role == "author" else 16384)
        )
        receipt.update(output=output, stageRef=source, outputDigest=sha(raw))
        if role == "author":
            (pub,) = run["outputPublications"]
            require(
                pub["output"] == slot and pub["source"] == output, "wrong publication"
            )
            if pub["status"] == "published":
                target = pub["target"]
                require(
                    target["namespace"] == "outputs"
                    and target["name"] == slot
                    and target["revision"]
                    and self.request(
                        self.path
                        + "/artifacts/outputs/"
                        + slot
                        + "?revision="
                        + quote(target["revision"]),
                        raw=True,
                        limit=len(raw),
                    )
                    == raw,
                    "wrong publication bytes",
                )
            else:
                require(
                    pub["status"] == "already_present" and "target" not in pub,
                    "publication failure",
                )
                target = self.upload(key + "-source", raw)
            receipt.update(publication=pub["status"], retained=target)
        else:
            require(type(decode(raw)) is dict, "invalid judgement")
        return receipt, raw
