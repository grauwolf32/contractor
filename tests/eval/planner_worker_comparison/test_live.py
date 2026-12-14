"""Real native schemas and durable external-consumer restart boundaries; no models."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import live
import yaml
from fixtures import ROOT
from jsonschema import Draft202012Validator

DIGEST = "sha256:" + "a" * 64
RESULT = "sha256:" + "b" * 64
ASSESSMENT = "sha256:" + "c" * 64
MID = "1" * 64


def usage(mid=MID):
    scope = {
        "memberId": mid,
        "kind": "workflow",
        "executions": [{"kind": "run", "id": "run-test"}],
        "missing": [],
        "interval": None,
    }
    return {
        name: {
            "value": None if name == "cachedInputTokens" else 17,
            "unit": "milliseconds"
            if name == "wallMs"
            else "calls"
            if name in {"modelCalls", "toolCalls", "toolFailures"}
            else "tokens",
            "completeness": "unavailable"
            if name == "cachedInputTokens"
            else "partial"
            if name == "totalTokens"
            else "complete",
            "sourceRefs": [DIGEST],
            "scope": scope,
        }
        for name in [
            "inputTokens",
            "outputTokens",
            "totalTokens",
            "cachedInputTokens",
            "modelCalls",
            "toolCalls",
            "toolFailures",
            "wallMs",
        ]
    }


def publication_record():
    return {
        "member": {"memberId": MID, "experimentId": "experiment", "planSha256": DIGEST},
        "nativeRow": {
            "execution": {
                "ref": {"kind": "run", "id": "run-test"},
                "state": "succeeded",
                "startedAt": None,
                "finishedAt": None,
                "reason": None,
            },
            "usage": usage(),
            "resultSha256": None,
            "assessmentSha256": None,
        },
        "artifact": {
            "scope": "run",
            "scopeId": "run-test",
            "namespace": "outputs",
            "name": "result",
            "revision": "r1",
            "sha256": DIGEST,
            "mediaType": "application/json",
            "sizeBytes": 17,
        },
        "quality": {"status": "pass", "checks": {"source": True}},
        "debug": {"complete": True},
    }


class PublicationClient:
    def __init__(self, folder, schemas, *, lose_response=False):
        self.folder, self.schemas = folder, schemas
        self.lose_response = lose_response
        self.committed, self.calls = {}, []

    def request(self, method, path, body=None, *, key=None, revision=None):
        if method == "GET":
            return {"revision": "1"}
        self.calls.append((path, copy.deepcopy(body), key, revision))
        kind = (
            "EvalResultInput"
            if path.endswith("/results")
            else "EvalAssessmentInput"
            if path.endswith("/assessments")
            else None
        )
        if kind:
            Draft202012Validator(
                {
                    "$ref": "#/components/schemas/" + kind,
                    "components": {"schemas": self.schemas},
                }
            ).validate(body)
            directory = (
                "publication-intents"
                if kind == "EvalResultInput"
                else "assessment-intents"
            )
            if not (self.folder / directory / (MID + ".json")).exists():
                raise AssertionError("write started before durable intent")
        if key in self.committed:
            original, receipt = self.committed[key]
            if original != (body, revision):
                raise AssertionError("same native key changed its request")
            return copy.deepcopy(receipt)
        receipt = {"recordSha256": RESULT if path.endswith("/results") else ASSESSMENT}
        self.committed[key] = (copy.deepcopy((body, revision)), receipt)
        if self.lose_response and kind:
            raise ConnectionError("response lost after native commit")
        return receipt


class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = yaml.safe_load(
            (ROOT.parents[2] / "api/openapi/contractor-public-v1.yaml").read_text()
        )["components"]["schemas"]

    def test_metadata_gate_preserves_sufficient_stand_admission_without_raising_eval_parallelism(
        self,
    ):
        import freeze_native

        class PreparationReached(Exception):
            pass

        for admission in [11, 12, 16]:
            with (
                self.subTest(admission=admission),
                tempfile.TemporaryDirectory() as directory,
            ):
                folder = Path(directory)
                token = folder / "token"
                token.write_text("test-token")

                class Client:
                    def __init__(self, capacity):
                        self.capacity = capacity

                    def request(self, method, path):
                        if method != "GET":
                            raise AssertionError(
                                "capacity gate attempted a provider mutation"
                            )
                        if path.endswith("/snapshot"):
                            return {
                                "allocations": [],
                                "runtimeAgents": [{"availableSlots": 4}] * 4,
                            }
                        if path.endswith("/scheduler"):
                            return {"modelLimits": {"fixture": self.capacity}}
                        if path.endswith("/control"):
                            return {"paused": False}
                        return {}

                with (
                    patch("live.route_services.route_config", return_value=[]),
                    patch("live.route_services.check", return_value=True),
                    patch("freeze_native.verify_lock", return_value={}),
                    patch("live.h.Client", return_value=Client(admission)),
                    patch(
                        "live.save_immutable", side_effect=PreparationReached
                    ) as save,
                ):
                    expected = ValueError if admission < 12 else PreparationReached
                    with self.assertRaises(expected):
                        freeze_native.prepare(
                            "http://127.0.0.1:8080",
                            token,
                            folder,
                            folder,
                            folder,
                            folder,
                        )
                    self.assertEqual(save.call_count, 0 if admission < 12 else 1)
                self.assertEqual(
                    json.loads((ROOT / "protocol.json").read_text())["concurrency"], 12
                )

    def test_native_registration_uses_artifact_capability_and_keeps_report_role(self):
        import freeze_native
        from fixtures import digest, encoded

        class DatasetReached(Exception):
            pass

        class Client:
            def request(self, method, path):
                if method != "GET":
                    raise AssertionError("unexpected API mutation")
                if path.endswith("/snapshot"):
                    return {
                        "allocations": [],
                        "runtimeAgents": [{"availableSlots": 4}] * 4,
                    }
                if path.endswith("/scheduler"):
                    return {"modelLimits": {"fixture": 12}}
                if path.endswith("/control"):
                    return {"paused": False}
                if "/workflows/" in path:
                    return {"stageTimeoutSeconds": 3600}
                return {}

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            token = folder / "token"
            token.write_text("test-token")
            package = folder / "authoring"
            package.mkdir()
            lock = {"cases": {}}
            live.save(
                package / "prepared.json",
                {
                    "sourceLockSha256": digest(encoded(lock)),
                    "resourceDigests": {},
                },
            )

            protocol_id = json.loads((ROOT / "protocol.json").read_text())["id"]

            def dataset(_project, body, **kwargs):
                self.assertEqual(body["datasetId"], protocol_id)
                self.assertEqual(body["source"]["revision"], protocol_id)
                self.assertEqual(kwargs["key"], protocol_id + "-dataset")
                self.assertEqual(len(body["cases"]), 4)
                for case in body["cases"]:
                    self.assertEqual(case["requires"], ["output.artifact@1"])
                    self.assertEqual(
                        case["outputs"]["report"],
                        {
                            "required": True,
                            "mediaTypes": ["application/json"],
                        },
                    )
                raise DatasetReached

            with (
                patch("live.route_services.route_config", return_value=[]),
                patch("live.route_services.check", return_value=True),
                patch("freeze_native.verify_lock", return_value=lock),
                patch("live.h.Client", return_value=Client()),
                patch("freeze_native.ManagedClient") as managed,
            ):
                native = managed.return_value.__enter__.return_value
                native.create_evaluation_project.return_value = {
                    "projectId": "project-test"
                }
                native.put_exact_project_artifact.return_value = {
                    "namespace": "planner-worker",
                    "name": "source",
                    "revision": "r1",
                }
                native.import_dataset.side_effect = dataset
                with self.assertRaises(DatasetReached):
                    freeze_native.prepare(
                        "http://127.0.0.1:8080", token, folder, folder, folder, folder
                    )
                self.assertEqual(native.put_exact_project_artifact.call_count, 4)
                self.assertEqual(
                    native.create_evaluation_project.call_args.kwargs["idempotency_key"],
                    protocol_id + "-project",
                )

    def test_cli_prepares_real_domain_validator_before_dispatch_and_closes_it(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            token = folder / "token"
            token.write_text("test-token")
            manifest = folder / "manifest.json"
            manifest.write_text(
                json.dumps({"api": "http://127.0.0.1:8080", "tokenFile": str(token)})
            )
            previous = live.h.os.environ.get(live.h.VALIDATOR_ENV)

            def dispatch(_client, _manifest, _folder):
                self.assertTrue(
                    live.h.valid_openapi(
                        {
                            "openapi": "3.1.0",
                            "info": {"title": "Control", "version": "1"},
                            "paths": {},
                        }
                    )
                )
                self.assertFalse(live.h.valid_openapi({"openapi": "invalid"}))

            with (
                patch("sys.argv", ["live.py", "--manifest", str(manifest)]),
                patch("live.h.Client"),
                patch("live.run", side_effect=dispatch) as run,
            ):
                live.main()
            run.assert_called_once()
            self.assertEqual(live.h.os.environ.get(live.h.VALIDATOR_ENV), previous)

    def test_accepted_external_scorer_is_exact_and_required(self):
        check = {
            "id": "artifact-quality",
            "evaluator": json.loads((live.ROOT / "protocol.json").read_text())[
                "scorerId"
            ],
            "implementationSha256": DIGEST,
            "required": True,
        }
        manifest = {"check": check, "scorerSha256": DIGEST}
        setup = {
            "checks": [check],
            "comparison": {"requiredEqual": ["source", "tasks"]},
        }
        live.verify_shared_check(setup, manifest)
        for changed in (
            [],
            [check, check],
            [{**check, "required": False}],
            [{**check, "parameters": {"relax": True}}],
            [{**check, "implementationSha256": "sha256:" + "e" * 64}],
            [{**check, "evaluator": "substituted@1"}],
        ):
            with (
                self.subTest(changed=changed),
                self.assertRaisesRegex(ValueError, "scorer"),
            ):
                live.verify_shared_check({**setup, "checks": changed}, manifest)
        with self.assertRaisesRegex(ValueError, "source/task"):
            live.verify_shared_check(
                {**setup, "comparison": {"requiredEqual": ["scorers"]}}, manifest
            )

    def test_release_drift_blocks_before_any_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            expected = {
                name: "before"
                for name in [
                    "source_commit",
                    "runtime_source_commit",
                    "cloud_runtime_revision",
                    "server_binary_sha256",
                ]
            }
            path.write_text(json.dumps({**expected, "source_commit": "changed"}))
            manifest = {
                "schemaVersion": "planner-worker-live/v7",
                "concurrency": 12,
                "expected": 40,
                "releaseManifestPath": str(path),
                "release": expected,
            }
            with self.assertRaisesRegex(ValueError, "release changed"):
                live.verify_remote(None, manifest)

    def test_native_result_and_assessment_schema_with_ambiguous_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            client = PublicationClient(folder, self.schemas, lose_response=True)
            record = publication_record()
            manifest = {
                "source": {
                    "system": "security-playground",
                    "id": "comparison-v5",
                    "revision": "5",
                    "sourceSha256": DIGEST,
                },
                "check": {
                    "id": "artifact-quality",
                    "evaluator": "planner-worker-domain@5",
                    "implementationSha256": DIGEST,
                },
            }
            live.publish(client, manifest, record, folder)
            assessment = json.loads(
                (folder / "assessment-intents" / (MID + ".json")).read_text()
            )
            self.assertEqual(assessment["checks"][0]["status"], "pass")
            # A resumed collector cannot recompute a different assessment under
            # an already-used native key, even if new observations arrive.
            record["quality"] = {"status": "fail", "checks": {"source": False}}
            live.publish(client, manifest, record, folder)
            self.assertEqual(
                json.loads(
                    (folder / "assessment-intents" / (MID + ".json")).read_text()
                ),
                assessment,
            )
            result = json.loads(
                (folder / "publication-intents" / (MID + ".json")).read_text()
            )
            self.assertEqual(result["usage"]["totalTokens"]["value"], 17)
            self.assertEqual(result["usage"]["totalTokens"]["completeness"], "partial")
            self.assertIsNone(result["usage"]["cachedInputTokens"]["value"])
            self.assertEqual(len(client.committed), 3)

    def test_selection_conflict_preserves_existing_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            client = PublicationClient(folder, self.schemas)
            record = publication_record()
            record["nativeRow"]["resultSha256"] = "sha256:" + "d" * 64
            manifest = {
                "source": {
                    "system": "security-playground",
                    "id": "comparison-v5",
                    "revision": "5",
                    "sourceSha256": DIGEST,
                },
                "check": {
                    "id": "artifact-quality",
                    "evaluator": "planner-worker-domain@5",
                    "implementationSha256": DIGEST,
                },
            }
            with self.assertRaisesRegex(ValueError, "existing selection"):
                live.publish(client, manifest, record, folder)
            self.assertFalse(
                any(path.endswith("/selections") for path, *_ in client.calls)
            )

    def test_retained_collection_is_reused_without_network_or_rescoring(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            member = {"memberId": MID}
            record = {
                "member": member,
                "run": {"runId": "run-test"},
                "quality": {"status": "fail"},
            }
            live.save_immutable(folder / "members" / (MID + ".json"), record)
            row = {"execution": {"ref": {"id": "run-test"}}}
            self.assertEqual(live.collect(None, {}, member, row, {}, folder), record)
            with self.assertRaisesRegex(ValueError, "execution changed"):
                live.collect(
                    None,
                    {},
                    member,
                    {"execution": {"ref": {"id": "other"}}},
                    {},
                    folder,
                )

    def test_wall_budget_keeps_full_unsubmitted_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            order = [f"{i:064x}" for i in range(40)]
            manifest = {
                "experimentId": "experiment",
                "planSha256": DIGEST,
                "memberOrder": order,
                "concurrency": 12,
                "memberMs": 4500000,
                "wallMs": 1000,
            }
            with (
                patch("live.verify_remote", return_value={}),
                patch("live.routes_ready", return_value=True),
                patch("live.h.submit_member") as submit,
                patch("live.h.finalize_experiment") as finalize,
            ):
                live.run(None, manifest, folder, clock=lambda: 0, pause=lambda _: None)
            submit.assert_not_called()
            finalize.assert_called_once()
            final = json.loads((folder / "dispatch-final.json").read_text())
            self.assertEqual(final["stopReason"], "wall_deadline")
            self.assertEqual(final["unsubmitted"], order)

    def test_twelve_admissions_and_resume_after_lost_submit_response(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            order = [f"{i:064x}" for i in range(40)]
            rows = {
                mid: {
                    "member": {
                        "memberId": mid,
                        "caseId": "source-short",
                        "variantId": "streamline-summary",
                    },
                    "execution": None,
                    "usage": None,
                }
                for mid in order
            }
            admitted, settled = set(), set()
            failed_once = [False]
            peak = [0]
            now = [0]
            manifest = {
                "experimentId": "experiment",
                "planSha256": DIGEST,
                "memberOrder": order,
                "concurrency": 12,
                "memberMs": 4500000,
                "wallMs": 86400000,
            }

            def submit(_client, member):
                mid = member["memberId"]
                admitted.add(mid)
                peak[0] = max(peak[0], len(admitted - settled))
                if not failed_once[0]:
                    failed_once[0] = True
                    raise ConnectionError("submit committed but response lost")
                return {"state": "accepted"}

            class Client:
                def pages(self, _path):
                    for mid in admitted:
                        rows[mid].update(
                            execution={
                                "ref": {"kind": "run", "id": mid},
                                "state": "succeeded",
                            },
                            usage=usage(mid),
                        )
                    return list(rows.values())

                def request(self, _method, path):
                    return {
                        "runId": path.rsplit("/", 1)[-1],
                        "deletable": True,
                        "state": "succeeded",
                    }

            def collect(_client, _manifest, member, row, run, _folder, **_kwargs):
                return {
                    "member": member,
                    "nativeRow": row,
                    "run": run,
                    "cost": {"pending": False},
                    "debug": {"complete": True},
                    "quality": {"status": "pass"},
                }

            def publish(_client, _manifest, record, _folder):
                settled.add(record["member"]["memberId"])

            def pause(seconds):
                now[0] += seconds

            with (
                patch("live.verify_remote", return_value=rows),
                patch("live.routes_ready", return_value=True),
                patch("live.h.submit_member", side_effect=submit),
                patch("live.collect", side_effect=collect),
                patch("live.publish", side_effect=publish),
                patch("live.h.finalize_experiment") as finalize,
            ):
                with self.assertRaises(ConnectionError):
                    live.run(
                        Client(), manifest, folder, clock=lambda: now[0], pause=pause
                    )
                state = json.loads((folder / "dispatch-state.json").read_text())
                self.assertEqual(len(state["admitted"]), 1)
                live.run(Client(), manifest, folder, clock=lambda: now[0], pause=pause)
                self.assertEqual(len(settled), 40)
                self.assertEqual(len(admitted), 40)
                self.assertEqual(peak[0], 12)
                self.assertEqual(
                    json.loads((folder / "dispatch-final.json").read_text())[
                        "unsubmitted"
                    ],
                    [],
                )
                finalize.assert_called_once()

    def test_member_deadline_rejection_and_late_trace_settlement(self):
        for mode in ["deadline", "rejected", "late_trace", "route_lost"]:
            with self.subTest(mode=mode):
                self._dispatch_scenario(mode)

    def _dispatch_scenario(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            order = [f"{i:064x}" for i in range(40)]
            rows = {
                mid: {"member": {"memberId": mid}, "execution": None, "usage": None}
                for mid in order
            }
            admitted, settled, cancelled = set(), set(), set()
            now, observations = [0], {}
            manifest = {
                "experimentId": "experiment",
                "planSha256": DIGEST,
                "memberOrder": order,
                "concurrency": 12,
                "memberMs": 1000 if mode == "deadline" else 4500000,
                "wallMs": 86400000,
            }

            def route_ready(_manifest):
                return mode != "route_lost" or not admitted

            def submit(_client, member):
                admitted.add(member["memberId"])
                return {"state": "rejected" if mode == "rejected" else "accepted"}

            class Client:
                def pages(self, _path):
                    for mid in admitted:
                        terminal = mode != "deadline" or mid in cancelled
                        rows[mid].update(
                            execution={
                                "ref": {"kind": "run", "id": mid},
                                "state": "cancelled"
                                if mid in cancelled
                                else "succeeded"
                                if terminal
                                else "running",
                            },
                            usage=usage(mid) if terminal else None,
                        )
                    return list(rows.values())

                def request(self, _method, path):
                    return {
                        "runId": path.rsplit("/", 1)[-1],
                        "deletable": True,
                        "state": "cancelled" if mode == "deadline" else "succeeded",
                    }

            def cancel(_client, member, *_args):
                mid = member["memberId"]
                cancelled.add(mid)
                rows[mid].update(
                    execution={
                        "ref": {"kind": "run", "id": mid},
                        "state": "cancelled",
                    },
                    usage=usage(mid),
                )

            def collect(_client, _manifest, member, row, run, _folder, **_kwargs):
                mid = member["memberId"]
                observations[mid] = observations.get(mid, 0) + 1
                return {
                    "member": member,
                    "nativeRow": row,
                    "run": run,
                    "cost": {"pending": False},
                    "debug": {
                        "complete": mode != "late_trace" or observations[mid] >= 3
                    },
                    "quality": {"status": "fail" if mode == "deadline" else "pass"},
                }

            def publish(_client, _manifest, record, _folder):
                if not record["debug"]["complete"]:
                    raise AssertionError("published before bounded trace settlement")
                settled.add(record["member"]["memberId"])

            def pause(seconds):
                now[0] += seconds

            with (
                patch("live.verify_remote", return_value=rows),
                patch("live.h.submit_member", side_effect=submit),
                patch("live.routes_ready", side_effect=route_ready),
                patch("live.h.cancel_and_join", side_effect=cancel),
                patch("live.collect", side_effect=collect),
                patch("live.publish", side_effect=publish),
                patch("live.h.finalize_experiment"),
            ):
                live.run(Client(), manifest, folder, clock=lambda: now[0], pause=pause)
            final = json.loads((folder / "dispatch-final.json").read_text())
            if mode == "deadline":
                self.assertEqual(final["stopReason"], "member_deadline")
                self.assertEqual(len(cancelled), 12)
                self.assertEqual(len(settled), 12)
                self.assertEqual(len(final["unsubmitted"]), 28)
            elif mode == "route_lost":
                self.assertEqual(final["stopReason"], "route_unavailable")
                self.assertEqual(len(admitted), 12)
                self.assertEqual(len(settled), 12)
                self.assertFalse(cancelled)
                self.assertEqual(len(final["unsubmitted"]), 28)
            elif mode == "rejected":
                self.assertEqual(final["stopReason"], "submission_rejected")
                self.assertEqual(len(admitted), 1)
                self.assertEqual(len(final["unsubmitted"]), 39)
            else:
                self.assertEqual(len(settled), 40)
                self.assertTrue(all(value == 3 for value in observations.values()))
