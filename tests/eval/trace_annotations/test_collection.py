import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import live
import scorer
import trace_recipe as r
from contractor_runtime.projectfs.overlay import _workspace_diff, encode_workspace_state


class NativeEvidenceContractTests(unittest.TestCase):
    def test_workflow_exports_are_exact_evidence_without_undeclared_native_outputs(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("a.py", "def handle(q):\n    return q\n")
        source = buf.getvalue()
        before = scorer.source_tree(source)
        after = before.clone()
        after.text_files["a.py"] = (
            "# @trace target=GET:/x args=q:tainted\n" + after.text_files["a.py"]
        )
        payloads = {
            "source": source,
            "report": b"# Source-backed trace",
            "workspace_state": encode_workspace_state(before, after),
            "workspace_diff": _workspace_diff(before, after, "", 1 << 20, 0).text.encode(),
        }
        parameters = {"target": "GET:/x", "objective": "trace", "context": "a.py handle"}
        source_identity = {"system": "fixture", "id": "case", "revision": "1"}
        usage = {"totalTokens": {"value": 7, "unit": "tokens", "completeness": "complete"}}
        execution = {"state": "succeeded", "ref": {"kind": "run", "id": "run-1"}}

        def ref(name):
            return {"namespace": "analysis", "name": name, "revision": "revision-" + name}

        run = {
            "runId": "run-1",
            "state": "succeeded",
            "deletable": True,
            "attempts": [{"stageExecutionId": "stage-1"}],
            "parameters": parameters,
            "inputs": {"source": ref("source")},
            "outputs": {
                "taint_report": ref("report"),
                "workspace_state": ref("workspace_state"),
                "workspace_diff": ref("workspace_diff"),
            },
        }

        class Client:
            def request(self, method, path, *, raw=False):
                if path == "/v1/runs/run-1":
                    return run
                if "/artifacts/" in path:
                    return payloads[path.split("?", 1)[0].rsplit("/", 1)[1]]
                if path.endswith("/llm-cost"):
                    return {"pending": False}
                return {"setup": {"source": source_identity}}

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "input.zip").write_bytes(source)
            manifest = {
                "cases": {"case": {"archive": "input.zip", "parameters": parameters}},
                "sourcePins": {
                    "case": {
                        "sourceSHA256": r.digest(source),
                        "expected": [{"file": "a.py", "function": "handle"}],
                    }
                },
                "traceDirectory": tmp,
                "experiment": {"id": "experiment-1"},
            }
            member = {
                "memberId": "member-1",
                "caseId": "case",
                "experimentId": "experiment-1",
                "planSha256": "sha256:" + "a" * 64,
            }
            with (
                patch.object(live.traces, "trace_spans", side_effect=ValueError),
                patch.object(live.h, "keyed_post", return_value={"recordSha256": "receipt"}) as put,
            ):
                collected = live.collect(
                    Client(), member, {"execution": execution, "usage": usage}, manifest, folder
                )
            submitted = put.call_args.args[2]
            self.assertEqual(submitted["outputs"], {})
            self.assertEqual(submitted["source"], source_identity)
            self.assertEqual(submitted["execution"], execution)
            self.assertEqual(submitted["usage"], usage)
            self.assertEqual(
                {e["id"] for e in submitted["evidence"]},
                {"taint_report", "workspace_state", "workspace_diff"},
            )
            self.assertTrue(collected["publication"])
            self.assertTrue(collected["structural"]["structural"])
            self.assertEqual(collected["structural"]["locationRecall"], 1)
            for evidence in submitted["evidence"]:
                name = evidence["id"]
                saved = (folder / "artifacts/member-1" / name).read_bytes()
                self.assertEqual(evidence["artifact"]["sha256"], r.digest(saved))
                self.assertEqual(evidence["artifact"]["scopeId"], "run-1")


if __name__ == "__main__":
    unittest.main()
