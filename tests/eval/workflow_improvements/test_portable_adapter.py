"""Exercise the pinned task adapter with actual format/receipt logic, no network."""

import json
import unittest

from playground_evals.adapters.contractor import ContractorAdapter
from playground_evals.contractor_v2 import ContractorRequestError
from playground_evals.formats import FormatError, freeze_record


class Response:
    def __init__(self, value, status=201):
        self.value = value
        self.status_code = status
        self.headers = {"ETag": '"1"'}


class Client:
    def __init__(self):
        self.calls = []
        self.receipts = {}
        self.created = 0
        self.lose_once = False

    def _request(self, method, path, *, headers, expected, content=None):
        raw = content or b""
        key = headers["Idempotency-Key"]
        self.calls.append((method, path, key, raw))
        if key in self.receipts:
            saved, response = self.receipts[key]
            if saved != (method, path, raw):
                raise ContractorRequestError("changed request", status_code=409)
            return response
        self.created += 1
        body = json.loads(raw) if raw else {}
        if path == "/v1/projects":
            value = {"projectId": "project-fixture", "kind": body["kind"]}
        elif path.endswith("/runs"):
            value = {"runId": "run-fixture"}
        elif path.endswith("/audits"):
            value = {"auditId": "audit-fixture"}
        elif path.endswith("/start"):
            value = {"audit": {"auditId": "audit-fixture", "state": "active"}}
        else:
            raise RuntimeError("Unexpected operation")
        response = Response(value)
        self.receipts[key] = ((method, path, raw), response)
        if self.lose_once:
            self.lose_once = False
            raise ContractorRequestError("response lost after commit")
        return response

    def _json_object(self, response):
        return response.value


def binding(mode):
    settings = {"mode": mode, "runtime_labels": ["facts-ab-debug"]}
    if mode == "workflow":
        settings.update(workflow="eval-source-scan-control@1", parameter_mapping={})
    else:
        settings["audit_profile"] = {"name": "openapi-nuclei-response-policy", "version": "1"}
    return freeze_record({
        "schema_version": "playground.binding/v1", "id": "fixture", "provider": "contractor@1",
        "capabilities": [], "connection": "demo", "settings": settings,
        "input_mapping": {}, "output_mapping": {}, "normalizers": [],
    })


def case():
    return {"id": "fixture", "task": {"kind": "check", "objective": "Owned fixture only", "parameters": {"server": "http://192.168.1.2:8901", "operations": '["#/paths/~1probe/get"]'}}, "inputs": {}, "requires": [], "outputs": {}}


class LocalAdapterTest(unittest.TestCase):
    def prepare(self, adapter, mode, receipts, data=None, labels=None):
        return adapter.prepare(data or case(), binding(mode), member_id="a" * 64, resources={}, receipts=receipts, labels=labels or {"purpose": "eval"})

    def test_workflow_uses_ordinary_project_and_canonical_local_request(self):
        client = Client()
        adapter = ContractorAdapter(client, "demo")
        project = self.prepare(adapter, "workflow", {})
        self.assertEqual(project.request["body"]["kind"], "project")
        receipts = {"project-create": adapter.submit(project, {})}
        run = self.prepare(adapter, "workflow", receipts)
        self.assertEqual(run.request["body"]["labels"], {"purpose": "eval", "local": ""})
        self.assertEqual(run.request["body"]["runtimeLabels"], ["facts-ab-debug"])
        receipts["run-create"] = adapter.submit(run, {})
        self.assertIsNone(self.prepare(adapter, "workflow", receipts))
        self.assertEqual(client.created, 2)

    def test_audit_forwards_exact_parameters_and_reconciles_lost_ack(self):
        client = Client()
        adapter = ContractorAdapter(client, "demo")
        project = self.prepare(adapter, "audit", {})
        receipts = {"project-create": adapter.submit(project, {})}
        audit = self.prepare(adapter, "audit", receipts)
        self.assertEqual(audit.request["body"]["parameters"], case()["task"]["parameters"])
        self.assertEqual(audit.request["body"]["labels"]["local"], "")
        client.lose_once = True
        uncertain = adapter.submit(audit, {})
        self.assertEqual(uncertain.status, "uncertain")
        accepted = adapter.reconcile(uncertain.intent, {})
        self.assertEqual(accepted.status, "accepted")
        self.assertEqual(accepted.intent.sha256, audit.sha256)
        self.assertEqual(client.created, 2)
        receipts["audit-create"] = accepted
        start = self.prepare(adapter, "audit", receipts)
        self.assertEqual(start.operation, "audit-start")
        receipts["audit-start"] = adapter.submit(start, {})
        self.assertIsNone(self.prepare(adapter, "audit", receipts))
        changed = case()
        changed["task"]["parameters"]["server"] = "http://192.168.1.3:8901"
        with self.assertRaises(FormatError):
            self.prepare(adapter, "audit", receipts, changed)
        self.assertEqual(client.created, 3)

    def test_cloud_override_and_hidden_truth_are_rejected_before_mutation(self):
        client = Client()
        adapter = ContractorAdapter(client, "demo")
        with self.assertRaises(FormatError):
            self.prepare(adapter, "workflow", {}, labels={"cloud": "cloudru1/htb"})
        hidden = {**case(), "evaluation": {"ground_truth": {"secret": "do not transmit"}}}
        with self.assertRaises(FormatError):
            self.prepare(adapter, "workflow", {}, hidden)
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
