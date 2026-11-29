import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from playground_evals.managed import validate

spec = importlib.util.spec_from_file_location(
    "fact_guidance_prepare", Path(__file__).with_name("prepare.py")
)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


class NativePreparationTests(unittest.TestCase):
    def test_memory_inputs_use_the_actual_canonical_snapshot_contract(self):
        from contractor_runtime.toolsets.security_findings.memories import select_memory

        for case, note in [
            ("named-memory", "edge_banner"),
            ("processing-only", "scratch"),
        ]:
            raw = (p.ROOT / "cases" / (case + ".json")).read_bytes()
            self.assertEqual(select_memory(raw, note), raw)

    def test_freezes_eight_identical_configuration_members_without_dispatch(self):
        calls = []

        class Client:
            def __init__(self, *args):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def create_evaluation_project(self, **kwargs):
                return {"projectId": "project_probe"}

            def put_exact_project_artifact(self, pid, **kwargs):
                calls.append(("upload", kwargs["name"]))
                return {
                    "namespace": kwargs["namespace"],
                    "name": kwargs["name"],
                    "revision": "revision_probe",
                }

            def import_dataset(self, pid, body, **kwargs):
                validate(body, "EvalDatasetInput")
                calls.append(("dataset", body))
                return {"revision": "r1"}

            def create_native(self, pid, body, **kwargs):
                validate(body, "EvalCreateExperiment")
                calls.append(("create", body))
                return {"experimentId": "experiment_probe"}, "etag"

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(p, "ManagedClient", Client),
        ):
            root = Path(folder)
            token = root / "token"
            token.write_text("test-only-token")
            p.prepare("http://example.invalid", token, root)
            manifest = json.loads((root / "manifest.json").read_text())
            body = next(x[1] for x in calls if x[0] == "create")
            draft = body["draft"]
            a, b = draft["variants"]
            self.assertEqual(
                {k: v for k, v in a.items() if k != "id"},
                {k: v for k, v in b.items() if k != "id"},
            )
            self.assertEqual(
                len(draft["caseIds"]) * len(draft["variants"]) * draft["repetitions"], 8
            )
            self.assertEqual(draft["budgets"]["maxInFlight"], 8)
            self.assertEqual(manifest["sourcePins"], p.pins())
            self.assertEqual([x[0] for x in calls].count("upload"), 4)
            with self.assertRaises(RuntimeError):
                p.prepare("http://example.invalid", token, root)


if __name__ == "__main__":
    unittest.main()
