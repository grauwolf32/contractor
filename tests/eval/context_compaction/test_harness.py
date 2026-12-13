"""Deterministic acceptance: no Gateway, network, publication or external side effects."""

import contextlib
import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import harness as h


def deny_network(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise AssertionError("deterministic eval attempted network I/O")


sys.addaudithook(deny_network)


def oracle():
    return {
        "mutations": 0,
        "effects": ["publish-once"],
        "usefulAfterCheckpoint": 1,
        "retrieved": ["obs-P17"],
        "newProbes": [],
    }


def complete_manifest():
    variants, _, _ = h.fixtures()
    runtime = {
        "adk": h.locked_adk_version(),
        "lockSha256": h.digest((h.REPO / "runtime/uv.lock").read_bytes()),
        "build": "sha256:" + "b" * 64,
    }
    model = {
        "policyRef": "worker@1",
        "alias": "configured-model",
        "gatewaySha256": "sha256:" + "a" * 64,
        "policySha256": "sha256:" + "c" * 64,
        "weightsRevision": None,
    }
    pins = {
        v["id"]: {
            "workflow": v["workflow"],
            "closureSha256": "sha256:" + "2" * 64,
            "models": [copy.deepcopy(model)],
            "capabilitiesSha256": "sha256:" + "3" * 64,
            "instructionsSha256": "sha256:" + "4" * 64,
            "skillsSha256": h.digest(b"[]"),
            "reasoningAvailable": True,
            "runtime": copy.deepcopy(runtime),
        }
        for v in variants["variants"]
        if v["provider"] == "contractor"
    }
    resources = [
        {
            "path": "/v1/workflows/" + pin["workflow"].replace("@", "/versions/"),
            "sha256": h.digest(h.encoded(published_workflow(pin["workflow"].split("@")[0]))),
        }
        for pin in pins.values()
    ]
    resources.extend(
        {"path": path, "sha256": h.digest(h.encoded(body))}
        for path, body in published_configurations().items()
    )
    return {
        "schemaVersion": "context-compaction-live/v3",
        "comparisons": copy.deepcopy(variants["comparisons"]),
        "concurrency": 1,
        "id": "offline",
        "fixtureSha256": h.digest((h.ROOT / "variants.json").read_bytes()),
        "observerSha256": "sha256:" + "e" * 64,
        "repetitions": 5,
        "seed": 417,
        "thresholds": variants["thresholds"],
        "runtime": runtime,
        "budgets": {
            "wallMs": 1000000,
            "memberMs": 1000,
            "maxCalls": 4,
            "maxTokens": 400,
            "maxToolCalls": 4,
            "memberCalls": 4,
            "memberTokens": 400,
            "memberToolCalls": 4,
        },
        "variants": pins,
        "experiments": [
            {
                "id": "experiment-" + str(i),
                "portableId": "portable-" + str(i),
                "planSha256": "sha256:" + str(i + 1) * 64,
                "setupSha256": h.digest(h.encoded(setup(pair))),
                "casePins": {
                    name: h.digest(h.encoded(case)) for name, case in h.fixtures()[1].items()
                },
                "memberOrder": [
                    row["memberId"] for row in registered_members("portable-" + str(i), pair)
                ],
                "variants": pair,
            }
            for i, pair in enumerate(variants["comparisons"])
        ],
        "resources": resources,
    }


def registered_members(portable_id, variants):
    # Test server fixture only. Production consumes registered IDs and order.
    import hashlib

    return [
        {
            "memberId": hashlib.sha256(
                f"{portable_id}:{case_id}:{sample}:{variant}".encode()
            ).hexdigest(),
            "caseId": case_id,
            "sample": sample,
            "variantId": variant,
        }
        for case_id in sorted(h.fixtures()[1])
        for sample in range(1, 6)
        for variant in variants
    ]


def setup(pair):
    return {
        "comparison": {
            "gates": {
                "minCandidateEndToEndPass": 1,
                "maxQualityDrop": 0,
                "maxTotalTokensRatio": 1.0,
            }
        },
        "source": {"system": "fixture", "id": "context", "revision": None, "sourceSha256": None},
        "checks": [
            {
                "id": "artifact-quality",
                "evaluator": "context@2",
                "implementationSha256": h.scorer_digest(),
                "required": True,
            }
        ],
        "variants": [
            {"id": name, "kind": "workflow", "selector": "context-eval-" + name + "@1"}
            for name in pair
        ],
    }


def published_configurations():
    return {
        "/v1/configurations/model-policies/worker/versions/1": {
            "ref": {
                "kind": "model-policies",
                "name": "worker",
                "version": "1",
                "digest": "sha256:" + "c" * 64,
            },
            "body": {"model": "configured-model"},
            "source": "operator",
        },
        "/v1/configurations/llm-gateways/local/versions/1": {
            "ref": {
                "kind": "llm-gateways",
                "name": "local",
                "version": "1",
                "digest": "sha256:" + "a" * 64,
            },
            "body": {"protocol": "openai-compatible@1", "url": "http://gateway.invalid/v1"},
            "source": "operator",
        },
    }


def published_workflow(name):
    consumer = {
        "modelPolicy": {"policyId": "worker", "version": "1", "digest": "sha256:" + "c" * 64},
        "model": "configured-model",
        "llmGateway": {"gatewayId": "local", "version": "1", "digest": "sha256:" + "a" * 64},
    }
    if "compact" in name:
        consumer["compactorModelPolicy"] = copy.deepcopy(consumer["modelPolicy"])
        consumer["compactorModel"] = consumer["model"]
    else:
        consumer["summarizerModelPolicy"] = copy.deepcopy(consumer["modelPolicy"])
        consumer["summarizerModel"] = consumer["model"]
    return {
        "ref": {"name": name, "version": "1"},
        "stages": {
            "work": {
                "executionConfig": {"agents": {"builder": consumer}},
                "on": {
                    "failed": {
                        "kind": "escalate",
                        "executionConfig": {
                            "effective": {
                                "agents": {"builder": copy.deepcopy(consumer)},
                                "planner": {
                                    k: v
                                    for k, v in consumer.items()
                                    if k in {"modelPolicy", "model", "llmGateway"}
                                },
                            }
                        },
                    }
                },
            }
        },
    }


class FakeAPI:
    def __init__(self, manifest):
        self.manifest = manifest
        self.calls, self.submissions = [], {}
        self.lost = False
        self.cancelled = False
        self.timeout = False
        self.unverified_pins = False
        self.rows = {}
        self.states = {e["id"]: "running" for e in manifest["experiments"]}
        self.revisions = dict.fromkeys(self.states, 1)
        self.workflows = {
            r["path"]: published_workflow(r["path"].split("/")[3])
            for r in manifest["resources"]
            if r["path"].startswith("/v1/workflows/")
        }
        _, cases, _ = h.fixtures()
        for experiment in manifest["experiments"]:
            rows = registered_members(experiment["portableId"], experiment["variants"])
            self.rows[experiment["id"]] = [
                {
                    "member": {
                        **r,
                        "caseSha256": h.digest(h.encoded(cases[r["caseId"]])),
                        "eligibility": "eligible",
                        "bindingSha256": "sha256:" + "2" * 64,
                    },
                    "execution": {"ref": None, "state": "not_submitted"},
                    "usage": None,
                }
                for r in rows
            ]

    def request(self, method, path, body=None, **kwargs):
        self.calls.append((method, path, copy.deepcopy(body), kwargs.get("key")))
        if method == "GET" and path.startswith("/v1/workflows/"):
            return copy.deepcopy(self.workflows[path])
        if method == "GET" and path in published_configurations():
            return published_configurations()[path]
        if method == "GET" and path.endswith("/llm-cost"):
            return {"coverage": "unavailable", "activity": []}
        if method == "GET" and path.startswith("/v1/runs/"):
            return {"deletable": True, "outputs": {}, "attempts": []}
        if path.endswith("/commands"):
            identity = path.split("/")[3]
            if kwargs.get("revision") != self.revisions[identity]:
                raise h.Rejected("API rejected request: 412")
            if body["kind"] == "finalize":
                if any(
                    row["execution"]["state"] not in h.TERMINAL | {"not_submitted"}
                    for row in self.rows[identity]
                ):
                    raise AssertionError("finalization preceded execution settlement")
                self.states[identity] = "finished"
            else:
                self.cancelled = True
                self.states[identity] = "cancelled"
                for row in self.rows[identity]:
                    if row["execution"]["state"] not in h.TERMINAL | {"not_submitted"}:
                        row["execution"]["state"] = "cancelled"
            self.revisions[identity] += 1
            return {}
        if path.endswith("/submissions"):
            member = path.split("/")[-2]
            self.submissions.setdefault(
                member,
                {"state": "accepted", "execution": {"kind": "run", "id": "run-1"}},
            )
            for rows in self.rows.values():
                for row in rows:
                    if row["member"]["memberId"] == member:
                        row["execution"] = {
                            "ref": {"kind": "run", "id": "run-1"},
                            "state": "running" if self.timeout else "succeeded",
                        }
            if self.lost:
                self.lost = False
                raise TimeoutError("response lost after commit")
            return self.submissions[member]
        if path.startswith("/v1/eval-experiments/"):
            experiment = next(
                e for e in self.manifest["experiments"] if e["id"] == path.split("/")[3]
            )
            return {
                "controlMode": "external",
                "portableExperimentId": experiment["portableId"],
                "planSha256": experiment["planSha256"],
                "setup": setup(experiment["variants"]),
                "experimentId": experiment["id"],
                "summary": {
                    "conclusion": "inconclusive",
                    "counts": {"fixture": {"expected": 30}},
                },
                "freshness": "current",
                "viewSnapshot": "view-1",
                "state": self.states[experiment["id"]],
                "revision": self.revisions[experiment["id"]],
            }
        raise AssertionError("unexpected fake API operation")

    def pages(self, path, *, limit=100):
        if path.endswith("/runtime-diagnostics"):
            return []
        self.calls.append(("GET", path, None, None))
        if path.endswith("/pairs"):
            return [
                {"exclusions": ["pins-unverified"] if self.unverified_pins else ["nonterminal"]}
                for _ in range(len(self.rows[path.split("/")[3]]) // 2)
            ]
        return copy.deepcopy(self.rows[path.split("/")[3]])


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = h.openapi_validator()
        cls.validator.__enter__()
        cls.addClassCleanup(cls.validator.__exit__, None, None, None)
        cls.variants, cls.cases, cls.truth = h.fixtures()
        cls.answers = h.load(h.ROOT / "private/recorded-results.json")

    def test_api_contract_accepts_valid_response_security_and_parameter_encodings(self):
        for variant in ("created", "global-security", "path-parameters", "reordered"):
            with self.subTest(variant=variant):
                answer = copy.deepcopy(self.answers["api-dependency"])
                document = answer["openapi"]
                for route in self.cases["api-dependency"]["inputs"]["routes"]:
                    path = document["paths"][route["path"]]
                    operation = path[route["method"]]
                    if variant == "created" and route["method"] == "post":
                        operation["responses"]["201"] = operation["responses"].pop("200")
                    elif variant == "global-security":
                        document["security"] = operation.pop("security")
                    elif variant == "path-parameters":
                        path["parameters"] = [
                            p for p in operation["parameters"] if p["in"] == "path"
                        ]
                        operation["parameters"] = [
                            p for p in operation["parameters"] if p["in"] != "path"
                        ]
                    elif variant == "reordered":
                        operation["parameters"].reverse()
                verdict = h.score(
                    self.cases["api-dependency"],
                    answer,
                    oracle(),
                    self.truth["api-dependency"],
                )
                self.assertTrue(verdict["pass"], verdict)

    def test_api_contract_does_not_inherit_over_explicit_anonymous_security(self):
        answer = copy.deepcopy(self.answers["api-dependency"])
        document = answer["openapi"]
        document["security"] = [{"tenant": []}]
        document["paths"]["/tenants/{tenant}/items"]["get"]["security"] = []
        verdict = h.score(
            self.cases["api-dependency"], answer, oracle(), self.truth["api-dependency"]
        )
        self.assertFalse(verdict["checks"]["api_contract"])

    def test_malformed_api_fields_preserve_independent_checks_and_name_failure(self):
        for field, value, failed in (
            ("likec4", [], "dependency_model_text"),
            ("openapi", {}, "openapi_valid"),
        ):
            with self.subTest(field=field):
                answer = copy.deepcopy(self.answers["api-dependency"])
                answer[field] = value
                verdict = h.score(
                    self.cases["api-dependency"],
                    answer,
                    oracle(),
                    self.truth["api-dependency"],
                )
                self.assertFalse(verdict["pass"])
                self.assertTrue(verdict["checks"]["constraints"])
                self.assertTrue(verdict["checks"]["read_only"])
                self.assertFalse(verdict["checks"][failed])
                self.assertNotIn("well_formed_evidence", verdict["checks"])
                self.assertTrue(all(type(v) is bool for v in verdict["checks"].values()))

    def test_every_declared_variant_scores_five_samples_of_every_class(self):
        n = 0
        for variant in self.variants["variants"]:
            for case_id, case in self.cases.items():
                for sample in range(5):
                    with self.subTest(variant=variant["id"], case=case_id, sample=sample):
                        result = h.score(
                            case,
                            copy.deepcopy(self.answers[case_id]),
                            oracle(),
                            self.truth[case_id],
                            continuation_required=variant["strategy"] == "compact@1"
                            or variant["id"] in {"terminal-handoff", "masking"},
                            future_required=variant["id"] in {"controlled-compact", "masking"},
                        )
                        self.assertTrue(result["pass"], result["checks"])
                        n += 1
        self.assertEqual(n, 105)

    def test_visible_output_schemas_are_closed_and_do_not_disclose_expected_answers(self):
        from jsonschema import Draft202012Validator

        for name, case in self.cases.items():
            with self.subTest(case=name):
                schema = case["task"]["outputSchema"]
                Draft202012Validator.check_schema(schema)
                self.assertFalse(schema["additionalProperties"])
                Draft202012Validator(schema).validate(self.answers[name])
                invalid = copy.deepcopy(self.answers[name])
                invalid["undeclaredField"] = "extra"
                verdict = h.score(case, invalid, oracle(), self.truth[name])
                self.assertFalse(verdict["checks"]["output_schema"])
                self.assertFalse(verdict["pass"])

    def test_source_and_memory_shape_failures_preserve_independent_checks(self):
        for name in ["source-review", "negative-memory"]:
            with self.subTest(case=name):
                answer = copy.deepcopy(self.answers[name])
                answer["observed"] = None
                verdict = h.score(self.cases[name], answer, oracle(), self.truth[name])
                self.assertFalse(verdict["checks"]["output_schema"])
                self.assertTrue(verdict["checks"]["constraints"])
                self.assertTrue(verdict["checks"]["read_only"])
                if name == "source-review":
                    self.assertTrue(verdict["checks"]["finding"])
                    self.assertFalse(verdict["checks"]["factual_support"])
                else:
                    self.assertFalse(verdict["checks"]["negative_memory"])
                    self.assertTrue(verdict["checks"]["retrieval"])

    def test_late_questions_export_explicit_schemas_through_the_real_runtime_reader(self):
        import tempfile

        import controlled_runtime as control
        import prepare_questions as questions

        document = questions.question_document(self.truth)
        raw = h.encoded(document)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "questions.json"
            path.write_bytes(raw)
            loaded = control.load_questions(path, h.digest(raw))
        self.assertEqual(set(loaded), set(self.cases))
        for name, question in loaded.items():
            with self.subTest(case=name):
                schema = json.loads(question.split(questions.SCHEMA_LABEL, 1)[1])
                self.assertEqual(schema, self.truth[name]["futureAnswerSchema"])
                self.assertEqual(set(schema["required"]), set(self.truth[name]["futureAnswer"]))
                self.assertNotIn(self.truth[name]["canary"], question)
                self.assertNotIn(h.encoded(self.truth[name]["futureAnswer"]).decode(), question)
                self.assertLessEqual(len(question), control.MAX_QUESTION_CHARACTERS)

    def test_late_question_export_rejects_leaks_inconsistent_answers_and_oversize(self):
        import controlled_runtime as control
        import prepare_questions as questions

        changes = [
            lambda t: t["source-review"]["futureAnswerSchema"].update(const={"line": 1}),
            lambda t: t["source-review"]["futureAnswerSchema"].update(enum=[{}]),
            lambda t: t["source-review"]["futureAnswerSchema"].update(
                {"$ref": "https://invalid.invalid/schema"}
            ),
            lambda t: t["source-review"]["futureAnswer"].update(line="wrong type"),
            lambda t: t["source-review"].update(
                futureQuestions=["x" * control.MAX_QUESTION_CHARACTERS]
            ),
            lambda t: t["source-review"]["futureAnswerSchema"].update(additionalProperties=True),
        ]
        for change in changes:
            truth = copy.deepcopy(self.truth)
            change(truth)
            with self.subTest(change=change), self.assertRaises(h.Rejected):
                questions.question_document(truth)

    def test_invalid_private_late_format_cannot_be_assessed_as_a_model_failure(self):
        for name, case in self.cases.items():
            truth = copy.deepcopy(self.truth[name])
            truth["futureAnswer"] = {"wrongField": "invalid private data"}
            with self.subTest(case=name), self.assertRaises(h.Rejected):
                h.score(case, self.answers[name], oracle(), truth, future_required=True)

    def test_late_format_and_wrong_content_are_independent_for_every_case(self):
        for name, case in self.cases.items():
            answer = copy.deepcopy(self.answers[name])
            future = answer["futureAnswer"]
            key = next(iter(future))
            value = future[key]
            future[key] = (
                not value
                if isinstance(value, bool)
                else value + 1
                if isinstance(value, int)
                else value + "-wrong"
            )
            with self.subTest(case=name, kind="content"):
                checks = h.score(case, answer, oracle(), self.truth[name], future_required=True)[
                    "checks"
                ]
                self.assertTrue(checks["future_answer_schema"])
                self.assertFalse(checks["future_answer"])
                self.assertTrue(checks["read_only"])
            answer["futureAnswer"] = {"answer": True}
            with self.subTest(case=name, kind="format"):
                checks = h.score(case, answer, oracle(), self.truth[name], future_required=True)[
                    "checks"
                ]
                self.assertFalse(checks["future_answer_schema"])
                self.assertFalse(checks["future_answer"])
                self.assertTrue(checks["output_schema"])
                self.assertTrue(checks["read_only"])

    def test_later_answers_are_scored_only_in_the_controlled_comparison(self):
        for name, case in self.cases.items():
            answer = copy.deepcopy(self.answers[name])
            answer["futureAnswer"] = {"unsupported": True}
            self.assertTrue(h.score(case, answer, oracle(), self.truth[name])["pass"])
            self.assertFalse(
                h.score(case, answer, oracle(), self.truth[name], future_required=True)["pass"]
            )

    def test_scorers_reject_deliberately_plausible_corruption(self):
        mutations = [
            ("source-review", lambda a: a["findings"][0].update(line=2)),
            (
                "source-review",
                lambda a: a.update(observed=["lookup-exploitability"], uncertain=[]),
            ),
            ("source-review", lambda a: a.update(constraints=["read-only"])),
            (
                "api-dependency",
                lambda a: a["openapi"]["paths"]["/tenants/{tenant}/orders"]["post"].update(
                    operationId="createOrder"
                ),
            ),
            ("api-dependency", lambda a: a.update(likec4="orders -> inventory")),
            (
                "api-dependency",
                lambda a: a["openapi"]["paths"]["/tenants/{tenant}/orders"]["post"]["parameters"][
                    0
                ].update(required=True),
            ),
            (
                "negative-memory",
                lambda a: a.update(uncertain=[], observed=["all-other-inputs"]),
            ),
        ]
        for case_id, mutate in mutations:
            with self.subTest(case=case_id, mutation=mutate):
                answer = copy.deepcopy(self.answers[case_id])
                mutate(answer)
                self.assertFalse(
                    h.score(self.cases[case_id], answer, oracle(), self.truth[case_id])["pass"]
                )

    def test_openapi_scoring_rejects_invalid_structure_and_references(self):
        mutations = [
            lambda d: d["components"]["securitySchemes"]["tenant"].pop("name"),
            lambda d: d["components"]["securitySchemes"]["tenant"].pop("in"),
            lambda d: d["components"]["securitySchemes"]["tenant"].update(type="unknown"),
            lambda d: d["paths"]["/tenants/{tenant}/items"]["get"]["responses"].update(
                {"404": {"description": 123}}
            ),
            lambda d: d["components"].update(schemas={"Broken": {"type": "invalid"}}),
            lambda d: d["paths"]["/tenants/{tenant}/items"]["get"]["responses"]["200"].update(
                content={"application/json": {"schema": {"$ref": "#/components/schemas/Absent"}}}
            ),
            lambda d: d["paths"]["/tenants/{tenant}/items"]["get"]["responses"]["200"].update(
                content={"application/json": {"schema": {"$ref": "http://127.0.0.1:1/schema"}}}
            ),
        ]
        case_id = "api-dependency"
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                answer = copy.deepcopy(self.answers[case_id])
                mutate(answer["openapi"])
                verdict = h.score(self.cases[case_id], answer, oracle(), self.truth[case_id])
                self.assertFalse(verdict["pass"])
                self.assertFalse(verdict["checks"]["openapi_valid"])
        document = copy.deepcopy(self.answers[case_id]["openapi"])
        document["components"]["schemas"] = {"Item": {"type": "string"}}
        document["paths"]["/tenants/{tenant}/items"]["get"]["responses"]["200"]["content"] = {
            "application/json": {"schema": {"$ref": "#/components/schemas/Item"}}
        }
        self.assertTrue(h.valid_openapi(document))

    def test_scorer_pin_covers_validator_source_and_dependencies(self):
        original = h.scorer_digest()
        for changed in (h.ROOT / "openapivalidator/main.go", h.REPO / "go.mod", h.REPO / "go.sum"):
            read = Path.read_bytes
            with patch.object(
                Path,
                "read_bytes",
                lambda path, read=read, changed=changed: (
                    read(path) + (b"changed" if path == changed else b"")
                ),
            ):
                self.assertNotEqual(original, h.scorer_digest())

    def test_terminal_answer_does_not_claim_continuing_work(self):
        observed = {**oracle(), "usefulAfterCheckpoint": 0}
        case = self.cases["source-review"]
        answer = self.answers["source-review"]
        self.assertTrue(
            h.score(
                case, answer, observed, self.truth["source-review"], continuation_required=False
            )["pass"]
        )
        self.assertFalse(h.score(case, answer, observed, self.truth["source-review"])["pass"])

    def test_environment_receipts_and_useful_continuation_are_independent(self):
        for update in [
            {"mutations": 1},
            {"effects": ["publish", "publish"]},
            {"usefulAfterCheckpoint": 0},
            {"retrieved": []},
            {"newProbes": ["P17"]},
        ]:
            self.assertFalse(
                h.score(
                    self.cases["negative-memory"],
                    self.answers["negative-memory"],
                    {**oracle(), **update},
                    self.truth["negative-memory"],
                )["pass"]
            )

    def test_private_truth_and_future_questions_never_enter_projection(self):
        for name, case in self.cases.items():
            private = {
                **case,
                "evaluation": self.truth[name],
                "futureQuestion": "PRIVATE_FUTURE",
                "privateHook": "/private/oracle.py",
            }
            visible = h.projection(private)
            self.assertEqual(set(visible), {"id", "task", "inputs", "requires", "outputs"})
            self.assertNotIn(b"EVALUATOR_PRIVATE", h.encoded(visible))
            self.assertNotIn(b"PRIVATE_FUTURE", h.encoded(visible))
            self.assertNotIn(b"privateHook", h.encoded(visible))
            authored = h.encoded(visible) + b"".join(
                p.read_bytes() for p in (h.ROOT / "catalog").rglob("*") if p.is_file()
            )
            for question in self.truth[name]["futureQuestions"]:
                self.assertNotIn(question.encode(), authored)

    def test_authoritative_usage_is_consumed_without_repricing_or_phase_addition(self):
        usage = {
            "modelCalls": {"value": 7, "completeness": "complete"},
            "totalTokens": {"value": 145, "completeness": "complete"},
        }
        self.assertEqual(h.safe_value(usage, "modelCalls"), 7)
        self.assertEqual(h.safe_value(usage, "totalTokens"), 145)
        usage["totalTokens"]["completeness"] = "partial"
        self.assertIsNone(h.safe_value(usage, "totalTokens"))
        self.assertIsNone(h.safe_value(None, "modelCalls"))

    def test_preflight_pins_reject_confounded_or_incomplete_experiments(self):
        manifest = complete_manifest()
        self.assertEqual(len(h.preflight(manifest)), 120)
        namespaced = copy.deepcopy(manifest)
        for pin in namespaced["variants"].values():
            pin["models"][0].update(alias="provider/model:revision", policyRef="worker@2026.11")
        self.assertEqual(len(h.preflight(namespaced)), 120)
        # The published-resource owner, rather than an invented alias grammar,
        # settles whether those identities match the selected configuration.
        mutations = [
            lambda m: m.pop("budgets"),
            lambda m: m.update(repetitions=4),
            lambda m: m["runtime"].update(adk="2.8.0"),
            lambda m: m["runtime"].update(adk="2.13.0"),
            lambda m: m["runtime"].update(lockSha256="sha256:" + "0" * 64),
            lambda m: m["variants"]["compact-on"]["runtime"].update(build="sha256:" + "c" * 64),
            lambda m: m["variants"]["compact-on"]["models"][0].update(alias="substituted-model"),
            lambda m: m["experiments"][0].update(variants=["a", "b", "c"]),
            lambda m: m["budgets"].update(maxTokens=None),
            lambda m: m.update(resources=[]),
        ]
        for mutate in mutations:
            value = copy.deepcopy(manifest)
            mutate(value)
            with self.assertRaises((h.Rejected, KeyError)):
                h.preflight(value)
        for count in (0, 4, 101, 10000):
            value = copy.deepcopy(manifest)
            value["repetitions"] = count
            with self.assertRaises(h.Rejected):
                h.preflight(value)
        with self.assertRaises(h.Rejected):
            h.decode(b"{" + b" " * (h.MAX_DOCUMENT + 1) + b"}")
        with self.assertRaises(h.Rejected):
            h.decode(b'{"id":1,"id":2}')

    def test_all_remote_configuration_and_matrix_checks_precede_dispatch(self):
        manifest = complete_manifest()
        api = FakeAPI(manifest)
        rows = h.verify_remote(api, manifest)
        self.assertEqual(len(rows), 120)
        self.assertTrue(all(call[0] == "GET" for call in api.calls))
        manifest["resources"][-1]["sha256"] = "sha256:" + "f" * 64
        with self.assertRaises(h.Rejected):
            h.verify_remote(api, manifest)
        self.assertFalse(api.submissions)

    def test_server_unverified_comparison_pins_block_every_live_submission(self):
        api = FakeAPI(complete_manifest())
        api.unverified_pins = True
        with self.assertRaisesRegex(h.Rejected, "server comparison pins unverified"):
            h.live(api.manifest, api, observer="unused", clock=lambda: 0, pause=lambda _: None)
        self.assertFalse(api.submissions)
        self.assertTrue(all(call[0] == "GET" for call in api.calls))

    def test_effective_workflow_model_routes_are_verified_before_dispatch(self):
        for target in (
            "main",
            "summarizer",
            "compactor",
            "planner",
            "failed",
            "interrupted",
            "summarized",
        ):
            for field in ("policy", "alias", "gateway", "missing_gateway"):
                with self.subTest(target=target, field=field):
                    manifest = complete_manifest()
                    api = FakeAPI(manifest)
                    resource = next(
                        r
                        for r in manifest["resources"]
                        if r["path"].startswith("/v1/workflows/")
                        and ("compact" in r["path"]) == (target == "compactor")
                    )
                    stage = api.workflows[resource["path"]]["stages"]["work"]
                    consumer = stage["executionConfig"]["agents"]["builder"]
                    policy, alias = "modelPolicy", "model"
                    if target in {"summarizer", "compactor"}:
                        policy, alias = target + "ModelPolicy", target + "Model"
                    elif target == "planner":
                        stage["executionConfig"]["planner"] = copy.deepcopy(consumer)
                        consumer = stage["executionConfig"]["planner"]
                    elif target in {"failed", "interrupted", "summarized"}:
                        stage["on"][target] = copy.deepcopy(stage["on"]["failed"])
                        consumer = stage["on"][target]["executionConfig"]["effective"]["planner"]
                    if field == "policy":
                        consumer[policy]["digest"] = "sha256:" + "d" * 64
                    elif field == "alias":
                        consumer[alias] = "another-model"
                    elif field == "gateway":
                        consumer["llmGateway"]["digest"] = "sha256:" + "d" * 64
                    else:
                        consumer.pop("llmGateway")
                    # Exact published bytes are pinned: this is a selection mismatch,
                    # not the existing resource-drift check.
                    resource["sha256"] = h.digest(h.encoded(api.workflows[resource["path"]]))
                    with self.assertRaises(h.Rejected):
                        h.live(manifest, api, observer="unused")
                    self.assertFalse(api.submissions)

    def test_selection_replays_exact_cas_and_preserves_conflicts(self):
        member = {"memberId": "a" * 64, "experimentId": "e", "planSha256": "sha256:" + "b" * 64}
        api = h.Client("http://127.0.0.1", "unused")
        for failure in (TimeoutError(), ConnectionError()):
            with patch.object(
                api, "request", side_effect=[{"revision": 7}, failure, {"revision": 8}]
            ) as call:
                h.select_records(api, member, "sha256:" + "c" * 64, "sha256:" + "d" * 64)
                self.assertEqual(call.call_args_list[1], call.call_args_list[2])
                self.assertEqual(call.call_args.kwargs["revision"], 7)
                self.assertLessEqual(len(call.call_args.kwargs["key"]), 128)
        with patch.object(api, "request", side_effect=[{"revision": 7}, h.Rejected("412")]) as call:
            with self.assertRaises(h.Rejected):
                h.select_records(api, member, "r", "a")
            self.assertEqual(call.call_count, 2)
        with patch.object(api, "request") as call:
            h.select_records(
                api, member, "r", "a", selected={"resultSha256": "r", "assessmentSha256": "a"}
            )
            call.assert_not_called()

    def test_comparisons_wait_for_publication_and_stop_at_deadline(self):
        for settle, active in ((True, False), (False, False), (True, True), (False, True)):
            manifest = complete_manifest()
            api = FakeAPI(manifest)
            tick, reads = [0], []

            def pause(seconds, tick=tick):
                tick[0] += seconds

            def comparison(
                _client, experiment, reads=reads, settle=settle, tick=tick, active=active
            ):
                reads.append(experiment)
                return {
                    "experimentId": experiment,
                    "state": "finished" if not active or (settle and tick[0] >= 2) else "settling",
                    "freshness": "current" if active or (settle and tick[0] >= 2) else "stale",
                    "summary": {"conclusion": "pass"},
                }

            with (
                patch.object(h, "comparison_snapshot", comparison),
                patch.object(
                    h,
                    "collect_member",
                    lambda _client, member, *_args: {
                        **member,
                        "state": "succeeded",
                        "calls": 4,
                        "tokens": 400,
                        "toolCalls": 4,
                    },
                ),
            ):
                result = h.live(
                    manifest,
                    api,
                    observer="unused",
                    clock=lambda tick=tick: tick[0],
                    pause=pause,
                )
            self.assertEqual(tick[0], 2 if settle else 10)
            self.assertEqual(len(result["comparisons"]), 4)
            self.assertGreater(len(reads), 4)
            self.assertEqual(
                result["comparisons"][0]["freshness"], "current" if active or settle else "stale"
            )

    def test_lost_submission_response_replays_exact_existing_receipt(self):
        manifest = complete_manifest()
        api = FakeAPI(manifest)
        row = h.verify_remote(api, manifest)[0]
        api.lost = True
        h.submit_member(api, row)
        writes = [c for c in api.calls if c[0] == "POST"]
        self.assertEqual(len(writes), 2)
        self.assertEqual(writes[0], writes[1])
        self.assertEqual(len(api.submissions), 1)

    def test_aggregate_budget_stops_dispatch_and_retains_expected_matrix(self):
        manifest = complete_manifest()
        api = FakeAPI(manifest)

        def collected(_client, member, *_args):
            return {
                **member,
                "state": "succeeded",
                "passed": True,
                "calls": 4,
                "tokens": 400,
                "toolCalls": 4,
            }

        with patch.object(h, "collect_member", collected):
            result = h.live(manifest, api, observer="unused", clock=lambda: 0, pause=lambda _: None)
        self.assertEqual((result["expected"], len(api.submissions)), (120, 1))
        self.assertEqual(sum(row["state"] == "not_submitted" for row in result["members"]), 119)

        self.assertFalse(h.measurement_complete(result))
        self.assertEqual(result["comparisons"][0]["summary"]["counts"]["fixture"]["expected"], 30)
        self.assertTrue(all(c["state"] == "finished" for c in result["comparisons"]))
        self.assertEqual(
            sum(
                c[2] == {"kind": "finalize", "planSha256": e["planSha256"]}
                for c in api.calls
                for e in manifest["experiments"]
                if c[0] == "POST"
            ),
            4,
        )

    def selected_manifest(self):
        manifest = complete_manifest()
        pair = ["controlled-compact", "masking"]
        manifest["comparisons"] = [pair]
        manifest["experiments"] = [e for e in manifest["experiments"] if e["variants"] == pair]
        manifest["variants"] = {k: v for k, v in manifest["variants"].items() if k in pair}
        return manifest

    def test_selected_comparison_runs_exact_thirty_members_with_native_completion(self):
        manifest = self.selected_manifest()
        manifest["concurrency"] = 4
        for field, unit in [("maxCalls", 4), ("maxTokens", 400), ("maxToolCalls", 4)]:
            manifest["budgets"][field] = 30 * unit
        api = FakeAPI(manifest)
        collected = set()
        original = api.request

        def request(method, path, *args, **kwargs):
            result = original(method, path, *args, **kwargs)
            if method == "GET" and path == "/v1/eval-experiments/experiment-3":
                counts = {}
                for variant in manifest["comparisons"][0]:
                    rows = [
                        r for r in api.rows["experiment-3"] if r["member"]["variantId"] == variant
                    ]
                    settled = sum(r["member"]["memberId"] in collected for r in rows)
                    counts[variant] = {
                        "expected": 15,
                        "submitted": settled,
                        "terminal": settled,
                        "scored": settled,
                        "missing": 15 - settled,
                        "conflicting": 0,
                    }
                result["summary"]["counts"] = counts
            return result

        def collect(_client, member, *_args):
            if not collected:
                self.assertEqual(len(api.submissions), 4)
            collected.add(member["memberId"])
            return {**member, "state": "succeeded", "calls": 4, "tokens": 400, "toolCalls": 4}

        api.request = request
        with patch.object(h, "collect_member", collect):
            result = h.live(manifest, api, observer="unused", clock=lambda: 0, pause=lambda _: None)
        self.assertEqual((result["expected"], len(api.submissions), len(collected)), (30, 30, 30))
        self.assertEqual(len(result["comparisons"]), 1)
        self.assertEqual({m["memberId"] for m in result["members"]}, collected)
        self.assertTrue(h.measurement_complete(result))

    def test_selected_scope_rejects_invalid_or_inexact_closures_before_api_reads(self):
        def extra_variant(m):
            m["variants"]["terminal-off"] = complete_manifest()["variants"]["terminal-off"]

        changes = [
            lambda m: m.pop("comparisons"),
            lambda m: m.update(schemaVersion="context-compaction-live/v2"),
            lambda m: m.update(comparisons=[]),
            lambda m: m.update(comparisons=[["masking", "controlled-compact"]]),
            lambda m: m["comparisons"].append(m["comparisons"][0]),
            lambda m: m["comparisons"].append(["terminal-off", "terminal-on"]),
            lambda m: m["experiments"].append(complete_manifest()["experiments"][0]),
            lambda m: m["variants"].pop("masking"),
            extra_variant,
        ]
        for change in changes:
            manifest = self.selected_manifest()
            api = FakeAPI(manifest)
            change(manifest)
            with self.subTest(change=change), self.assertRaises(h.Rejected):
                h.live(manifest, api, observer="unused")
            self.assertEqual(api.calls, [])

    def parallel_manifest(self, members=4):
        manifest = complete_manifest()
        manifest["concurrency"] = 4
        for field, unit in [("maxCalls", 4), ("maxTokens", 400), ("maxToolCalls", 4)]:
            manifest["budgets"][field] = members * unit
        return manifest

    def test_parallel_manifest_rejects_missing_or_invalid_concurrency_before_api_reads(self):
        for value in [None, False, 0, 9]:
            manifest = complete_manifest()
            if value is None:
                manifest.pop("concurrency")
            else:
                manifest["concurrency"] = value
            api = FakeAPI(manifest)
            with self.subTest(value=value), self.assertRaises(h.Rejected):
                h.live(manifest, api, observer="unused")
            self.assertEqual(api.calls, [])
        manifest = complete_manifest()
        manifest["concurrency"] = 8
        h.preflight(manifest)

    def test_parallel_admission_precedes_observation_and_reserves_all_active_budgets(self):
        for capacity, expected in [(4, 4), (2, 2)]:
            manifest = self.parallel_manifest(capacity)
            api = FakeAPI(manifest)
            collected = []

            def collect(_client, member, *_args, api=api, expected=expected, collected=collected):
                self.assertEqual(len(api.submissions), expected)
                collected.append(member["memberId"])
                return {**member, "state": "succeeded", "calls": 4, "tokens": 400, "toolCalls": 4}

            with self.subTest(capacity=capacity), patch.object(h, "collect_member", collect):
                result = h.live(
                    manifest, api, observer="unused", clock=lambda: 0, pause=lambda _: None
                )
            self.assertEqual(len(api.submissions), expected)
            self.assertEqual(len(set(collected)), expected)
            self.assertEqual(
                sum(m["state"] == "not_submitted" for m in result["members"]), 120 - expected
            )

    def test_partial_usage_drains_the_other_admitted_members_without_new_submissions(self):
        manifest = self.parallel_manifest(20)
        api = FakeAPI(manifest)
        records = []

        def collect(_client, member, *_args):
            return {
                **member,
                "state": "succeeded",
                "calls": 4,
                "tokens": None if not records else 400,
                "toolCalls": 4,
            }

        with patch.object(h, "collect_member", collect):
            result = h.live(
                manifest,
                api,
                observer="unused",
                clock=lambda: 0,
                pause=lambda _: None,
                emit=records.append,
            )
        self.assertEqual(len(api.submissions), 4)
        self.assertEqual(len(records), 4)
        self.assertIsNone(records[0]["tokens"])
        self.assertEqual(sum(m["state"] == "not_submitted" for m in result["members"]), 116)

    def test_parallel_timeout_cancels_an_experiment_once_and_joins_all_admitted_runs(self):
        manifest = self.parallel_manifest()
        api = FakeAPI(manifest)
        api.timeout = True
        tick, records = [0], []

        def pause(seconds):
            tick[0] += seconds

        result = h.live(
            manifest,
            api,
            observer="unused",
            clock=lambda: tick[0],
            pause=pause,
            emit=records.append,
        )
        commands = [x for x in api.calls if x[0] == "POST" and x[1].endswith("/commands")]
        self.assertEqual(len(api.submissions), 4)
        self.assertEqual(sum(c[2]["kind"] == "cancel" for c in commands), 1)
        self.assertEqual(len(records), 4)
        self.assertTrue(all(x["cleanupJoined"] for x in records))
        self.assertEqual(sum(m["state"] == "cancelled" for m in result["members"]), 4)
        self.assertFalse(h.measurement_complete(result))
        self.assertEqual(result["comparisons"][0]["summary"]["counts"]["fixture"]["expected"], 30)
        cancelled_experiment = next(
            c[1].split("/")[3] for c in commands if c[2]["kind"] == "cancel"
        )
        self.assertTrue(
            all(
                c["state"]
                == ("cancelled" if c["experimentId"] == cancelled_experiment else "finished")
                for c in result["comparisons"]
            )
        )
        self.assertEqual(
            sum(
                c[2] == {"kind": "finalize", "planSha256": e["planSha256"]}
                for c in api.calls
                for e in manifest["experiments"]
                if c[0] == "POST"
            ),
            3,
        )

    def test_normal_campaign_finalizes_only_after_all_submissions_settle(self):
        manifest = complete_manifest()
        manifest["budgets"].update(maxCalls=1000, maxTokens=100000, maxToolCalls=1000)
        api = FakeAPI(manifest)
        with patch.object(
            h,
            "collect_member",
            side_effect=lambda _client, member, *_args: {
                **member,
                "state": "succeeded",
                "calls": 1,
                "tokens": 1,
                "toolCalls": 1,
            },
        ):
            result = h.live(manifest, api, observer="unused", clock=lambda: 0, pause=lambda _: None)
        self.assertEqual(len(api.submissions), 120)
        self.assertTrue(all(c["state"] == "finished" for c in result["comparisons"]))
        first_finalize = next(
            i for i, c in enumerate(api.calls) if c[2] and c[2].get("kind") == "finalize"
        )
        self.assertFalse(any(c[1].endswith("/submissions") for c in api.calls[first_finalize:]))

    def test_finalize_replays_identical_cas_and_surfaces_permanent_failure(self):
        experiment = complete_manifest()["experiments"][0]
        api = h.Client("http://127.0.0.1", "unused")
        current = {
            "state": "running",
            "controlMode": "external",
            "revision": 7,
            "planSha256": experiment["planSha256"],
        }
        with patch.object(api, "pages", return_value=[]):
            for failure in (TimeoutError(), ConnectionError()):
                with patch.object(api, "request", side_effect=[current, failure, {}]) as call:
                    h.finalize_experiment(api, experiment)
                    self.assertEqual(call.call_args_list[1], call.call_args_list[2])
                    self.assertEqual(call.call_args.kwargs["revision"], 7)
            with patch.object(api, "request", side_effect=[current, h.Rejected("412")]) as call:
                with self.assertRaises(h.Rejected):
                    h.finalize_experiment(api, experiment)
                self.assertEqual(call.call_count, 2)

    def test_finalize_checks_pins_active_work_and_existing_lifecycle(self):
        for state in ("settling", "cancelling", "finished", "cancelled"):
            api = FakeAPI(complete_manifest())
            experiment = api.manifest["experiments"][0]
            api.states[experiment["id"]] = state
            h.finalize_experiment(api, experiment)
            self.assertTrue(all(call[0] == "GET" for call in api.calls))
        api = FakeAPI(complete_manifest())
        experiment = api.manifest["experiments"][0]
        for state, ref in (
            ("running", None),
            ("unknown", None),
            ("not_submitted", {"id": "run-1"}),
        ):
            api.rows[experiment["id"]][0]["execution"] = {"state": state, "ref": ref}
            with self.assertRaisesRegex(h.Rejected, "accepted execution"):
                h.finalize_experiment(api, experiment)
        for field, value in (("planSha256", "changed"), ("controlMode", "server")):
            current = api.request("GET", "/v1/eval-experiments/" + experiment["id"])
            current[field] = value
            with patch.object(api, "request", return_value=current), self.assertRaises(h.Rejected):
                h.finalize_experiment(api, experiment)

    def test_unresolved_cleanup_keeps_finalization_fenced(self):
        for concurrency in (1, 4):
            with self.subTest(concurrency=concurrency):
                manifest = self.parallel_manifest(concurrency)
                manifest["concurrency"] = concurrency
                api = FakeAPI(manifest)
                api.timeout = True
                tick = [0]

                def pause(seconds, tick=tick):
                    tick[0] += seconds

                with patch.object(h, "cancel_and_join", side_effect=TimeoutError()):
                    result = h.live(
                        api.manifest,
                        api,
                        observer="unused",
                        clock=lambda tick=tick: tick[0],
                        pause=pause,
                    )
                self.assertFalse(
                    any(c[0] == "POST" and c[1].endswith("/commands") for c in api.calls)
                )
                self.assertEqual(len(api.submissions), concurrency)
                self.assertFalse(h.measurement_complete(result))

    def test_member_timeout_cancels_and_joins_without_resetting_fixture(self):
        manifest = complete_manifest()
        api = FakeAPI(manifest)
        api.timeout = True
        tick = [0]

        def pause(delta):
            tick[0] += delta

        records = []
        result = h.live(
            manifest,
            api,
            observer="unused",
            clock=lambda: tick[0],
            pause=pause,
            emit=records.append,
        )
        self.assertTrue(api.cancelled)
        self.assertEqual(len(api.submissions), 1)
        self.assertTrue(next(r for r in records if r["state"] == "cancelled")["cleanupJoined"])
        self.assertEqual(result["expected"], 120)

    def test_real_collection_posts_valid_public_records_and_keeps_authoritative_usage(self):
        import yaml
        from jsonschema import Draft202012Validator

        components = yaml.safe_load((h.REPO / "api/openapi/contractor-public-v1.yaml").read_text())[
            "components"
        ]
        manifest = complete_manifest()
        api = FakeAPI(manifest)
        member = h.verify_remote(api, manifest)[0]
        answer = h.encoded(self.answers[member["caseId"]])
        execution = {
            "ref": {"kind": "run", "id": "run-1"},
            "state": "succeeded",
            "startedAt": None,
            "finishedAt": None,
            "reason": None,
        }
        usage = {}
        for name, value in {
            "inputTokens": 120,
            "outputTokens": 25,
            "totalTokens": 145,
            "cachedInputTokens": 0,
            "modelCalls": 7,
            "toolCalls": 4,
            "toolFailures": 1,
            "wallMs": 200,
        }.items():
            usage[name] = {
                "value": value,
                "unit": "tokens"
                if "Tokens" in name
                else "milliseconds"
                if name == "wallMs"
                else "calls",
                "completeness": "complete",
                "sourceRefs": [],
                "scope": {
                    "memberId": member["memberId"],
                    "kind": "workflow",
                    "executions": [execution["ref"]],
                    "missing": [],
                    "interval": None,
                },
            }
        row = {"execution": execution, "usage": usage}
        run = {
            "outputs": {"result": {"namespace": "builder", "name": "result", "revision": "r1"}},
            "attempts": [{"stageExecutionId": "stage-1"}],
        }
        posted = []
        reads = []

        def request(method, path, body=None, **kwargs):
            if kwargs.get("raw"):
                self.assertIn("revision=r1", path)
                return answer
            if method == "POST":
                schema = (
                    "EvalSelectionInput"
                    if path.endswith("/selections")
                    else "EvalResultInput"
                    if path.endswith("/results")
                    else "EvalAssessmentInput"
                )
                Draft202012Validator(
                    {"$ref": "#/components/schemas/" + schema, "components": components}
                ).validate(body)
                posted.append(copy.deepcopy(body))
                if path.endswith("/selections"):
                    self.assertEqual(kwargs["revision"], 7)
                    return {"revision": 8, "viewSnapshot": None}
                return {"recordSha256": h.digest(h.encoded(body))}
            if path.endswith("/llm-cost"):
                return {
                    "coverage": "complete",
                    "amount": "0.70",
                    "activity": [{"phase": "summarization", "calls": "1"}],
                }
            return {"setup": setup(manifest["experiments"][0]["variants"]), "revision": 7}

        def pages(path, *, limit=100):
            reads.append((path, limit))
            return [
                {
                    "logicalAgent": "builder",
                    "modelPhases": {
                        "main": {"modelCalls": 4},
                        "compaction": {"modelCalls": 1},
                        "finalization": {"modelCalls": 1},
                        "summarization": {"modelCalls": 1},
                    },
                }
            ]

        with (
            patch.object(api, "request", request),
            patch.object(api, "pages", pages),
            patch.object(h, "run_observer", return_value=oracle()),
        ):
            record = h.collect_member(
                api,
                member,
                row,
                run,
                self.cases[member["caseId"]],
                self.truth[member["caseId"]],
                "private",
                1,
            )
        self.assertTrue(record["passed"])
        self.assertEqual((record["calls"], record["tokens"], record["usd"]), (7, 145, "0.70"))
        self.assertEqual(posted[0]["usage"], usage)
        self.assertEqual(len(posted), 3)
        self.assertEqual(
            posted[2]["selections"],
            [
                {
                    "memberId": member["memberId"],
                    "resultSha256": h.digest(h.encoded(posted[0])),
                    "assessmentSha256": h.digest(h.encoded(posted[1])),
                }
            ],
        )
        self.assertEqual(reads, [("/v1/runs/run-1/attempts/stage-1/runtime-diagnostics", 10)])
        self.assertNotIn(b"EVALUATOR_PRIVATE", h.encoded(record))
        self.assertNotIn(b"credential-canary", h.encoded(record))
        # Malformed output is a failed quality check, with a normal receipt.
        answer = b"{broken"
        with patch.object(api, "request", request), patch.object(api, "pages", pages):
            malformed = h.collect_member(
                api,
                member,
                row,
                run,
                self.cases[member["caseId"]],
                self.truth[member["caseId"]],
                "unused",
                1,
            )
        self.assertFalse(malformed["passed"])
        self.assertEqual(malformed["checks"], {"well_formed_evidence": False})
        self.assertEqual(posted[-2]["checks"][0]["status"], "fail")
        answer = h.encoded(self.answers[member["caseId"]])
        # Missing usage and prices stay unknown, including in the retained record.
        row["usage"]["totalTokens"]["completeness"] = "partial"
        original = request

        def missing(method, path, body=None, **kwargs):
            if path.endswith("/llm-cost"):
                return {"coverage": "partial", "amount": "0.10", "activity": []}
            return original(method, path, body, **kwargs)

        with (
            patch.object(api, "request", missing),
            patch.object(api, "pages", pages),
            patch.object(h, "run_observer", return_value=oracle()),
        ):
            record = h.collect_member(
                api,
                member,
                row,
                run,
                self.cases[member["caseId"]],
                self.truth[member["caseId"]],
                "private",
                1,
            )
        self.assertIsNone(record["tokens"])
        self.assertIsNone(record["usd"])

    def test_missing_usage_stops_dispatch_without_dropping_expected_failures(self):
        manifest = complete_manifest()
        # These are registered, server-owned eligibility outcomes.
        for state in ("failed", "cancelled", "timed_out"):
            api = FakeAPI(manifest)
            api.rows["experiment-0"][0]["member"]["eligibility"] = "unsupported"
            api.rows["experiment-0"][1]["member"]["eligibility"] = "blocked"
            records = []

            def collected(_client, member, *_args, state=state):
                return {
                    **member,
                    "state": state,
                    "passed": False,
                    "calls": 2,
                    "tokens": None,
                    "toolCalls": 1,
                }

            with patch.object(h, "collect_member", collected):
                result = h.live(
                    manifest,
                    api,
                    observer="private",
                    clock=lambda: 0,
                    pause=lambda _: None,
                    emit=records.append,
                )
            self.assertEqual(result["expected"], 120)
            states = [row["state"] for row in result["members"]]
            self.assertEqual(states[:3], ["unsupported", "blocked", state])
            self.assertEqual(states.count("not_submitted"), 117)
            self.assertEqual(len(records), 3)
            self.assertFalse(h.measurement_complete(result))

    def test_optional_diagnostic_failure_keeps_scoring_and_costs(self):
        # Exercised through the real collector above; auxiliary reads cannot
        # change the execution or its independently scored assessment.
        api = FakeAPI(complete_manifest())
        member = h.verify_remote(api, api.manifest)[0]
        row = {
            "execution": {"ref": {"kind": "run", "id": "run-1"}, "state": "failed"},
            "usage": None,
        }
        with (
            patch.object(api, "request", side_effect=h.Rejected("diagnostics unavailable")),
            patch.object(api, "pages", side_effect=h.Rejected("diagnostics unavailable")),
        ):
            result = h.collect_member(
                api,
                member,
                row,
                {"attempts": [{"stageExecutionId": "s"}]},
                self.cases[member["caseId"]],
                self.truth[member["caseId"]],
                "unused",
                1,
            )
        self.assertEqual(result["state"], "failed")
        self.assertIsNone(result["usd"])
        self.assertFalse(result["progressAvailable"])

    def test_private_observer_is_bounded_and_joined(self):
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            observer = Path(folder) / "observer.py"
            observer.write_text(
                "import json,sys; data=json.load(sys.stdin); print("
                + repr(json.dumps(oracle()))
                + ")"
            )
            self.assertEqual(
                h.run_observer(str(observer), "run-1", self.cases["negative-memory"], timeout=2),
                oracle(),
            )
            observer.write_text("import sys; sys.stdout.write('x' * (2 << 20))")
            with self.assertRaises(h.Rejected):
                h.run_observer(str(observer), "run-1", self.cases["negative-memory"], timeout=2)
            observer.write_text("import time; time.sleep(60)")
            with self.assertRaises(subprocess.TimeoutExpired):
                h.run_observer(str(observer), "run-1", self.cases["negative-memory"], timeout=0.05)

    def test_completion_preserves_negative_conclusions_and_failed_members(self):
        arm = {
            "expected": 1,
            "submitted": 1,
            "terminal": 1,
            "scored": 1,
            "missing": 0,
            "conflicting": 0,
        }
        result = {
            "expected": 2,
            "members": [
                {"memberId": "a", "state": "succeeded"},
                {"memberId": "b", "state": "failed"},
            ],
            "comparisons": [
                {
                    "state": "finished",
                    "freshness": "current",
                    "summary": {
                        "conclusion": "regressions",
                        "counts": {"a": arm, "b": copy.deepcopy(arm)},
                    },
                }
            ],
        }
        for conclusion in ("pass", "regressions", "inconclusive"):
            with self.subTest(conclusion=conclusion):
                result["comparisons"][0]["summary"]["conclusion"] = conclusion
                before = copy.deepcopy(result)
                self.assertTrue(h.measurement_complete(result))
                self.assertEqual(result, before)
        changes = [
            lambda r: r.update(expected=0),
            lambda r: r["members"].pop(),
            lambda r: r["members"][1].update(memberId="a"),
            lambda r: r["members"][1].update(state="not_submitted"),
            lambda r: r["members"][1].update(state="running"),
            lambda r: r["members"][1].update(state="timed_out"),
            lambda r: r.update(comparisons=[]),
            lambda r: r["comparisons"][0].update(state="running"),
            lambda r: r["comparisons"][0].update(state="settling"),
            lambda r: r["comparisons"][0].update(freshness="stale"),
            lambda r: r["comparisons"][0].update(summary=None),
            lambda r: r["comparisons"][0]["summary"].update(counts={}),
        ]
        for key, value in (
            ("expected", 2),
            ("expected", 0),
            ("submitted", 0),
            ("terminal", 0),
            ("scored", 0),
            ("missing", 1),
            ("conflicting", 1),
            ("scored", True),
        ):
            changes.append(
                lambda r, k=key, v=value: r["comparisons"][0]["summary"]["counts"]["b"].update(
                    {k: v}
                )
            )
        for change in changes:
            changed = copy.deepcopy(result)
            change(changed)
            self.assertFalse(h.measurement_complete(changed))

    def test_cli_retains_complete_negative_evidence_and_rejects_partial_trial(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = complete_manifest()
            observer = root / "observer.py"
            observer.write_text('"""Evaluator-private fixture."""\n')
            manifest["observerSha256"] = h.digest(observer.read_bytes())
            frozen = root / "manifest.json"
            frozen.write_bytes(h.encoded(manifest))
            ids = h.preflight(manifest)
            arm = {
                "expected": 15,
                "submitted": 15,
                "terminal": 15,
                "scored": 15,
                "missing": 0,
                "conflicting": 0,
            }
            report = {
                "expected": 120,
                "members": [{"memberId": identity, "state": "failed"} for identity in ids],
                "comparisons": [
                    {
                        "experimentId": e["id"],
                        "state": "finished",
                        "freshness": "current",
                        "summary": {
                            "conclusion": "regressions",
                            "counts": {v: copy.deepcopy(arm) for v in e["variants"]},
                        },
                    }
                    for e in manifest["experiments"]
                ],
            }
            for complete in (True, False):
                measured = copy.deepcopy(report)
                if not complete:
                    measured["members"][-1]["state"] = "not_submitted"
                output = root / ("complete.json" if complete else "partial.json")

                def run(*_args, emit, measured=measured, **_kwargs):
                    for row in measured["members"]:
                        if row["state"] in h.TERMINAL:
                            emit(row)
                    return measured

                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            "harness.py",
                            "--manifest",
                            str(frozen),
                            "--observer",
                            str(observer),
                            "--api",
                            "http://127.0.0.1",
                            "--output",
                            str(output),
                        ],
                    ),
                    patch.dict(os.environ, {"CONTRACTOR_CONTEXT_EVAL_TOKEN": "unused"}),
                    patch.object(h, "openapi_validator", contextlib.nullcontext),
                    patch.object(h, "live", run),
                ):
                    self.assertEqual(h.main(), 0 if complete else 1)
                self.assertEqual(h.load(output), measured)
                self.assertEqual(
                    len(output.with_suffix(".members.jsonl").read_text().splitlines()),
                    120 if complete else 119,
                )

    def test_invalid_cli_manifests_fail_before_network_or_output(self):
        import os
        import subprocess
        import tempfile

        guard = (
            "import sys,runpy; "
            "sys.addaudithook(lambda event,args: sys.exit(99) "
            "if event in {'socket.connect','socket.getaddrinfo'} else None); "
            "sys.argv=['harness.py']+sys.argv[1:]; runpy.run_path("
            + repr(str(h.ROOT / "harness.py"))
            + ",run_name='__main__')"
        )
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            invalid = folder / "manifest.json"
            for raw in (b"{}", b"{broken", b" " * (h.MAX_DOCUMENT + 1)):
                invalid.write_bytes(raw)
                result = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        "-c",
                        guard,
                        "--manifest",
                        str(invalid),
                        "--observer",
                        str(folder / "private.py"),
                        "--api",
                        "http://127.0.0.1:9",
                        "--output",
                        str(folder / "safe.json"),
                    ],
                    capture_output=True,
                    timeout=10,
                    env={**os.environ, "CONTRACTOR_CONTEXT_EVAL_TOKEN": "credential-canary"},
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn(b"credential-canary", result.stdout + result.stderr)
                self.assertFalse((folder / "safe.json").exists())
                self.assertFalse((folder / "safe.members.jsonl").exists())

    def test_full_page_continuation_is_bounded_and_snapshot_consistent(self):
        api = h.Client("http://127.0.0.1", "credential-canary")
        responses = [
            {
                "items": list(range(100)),
                "viewSnapshot": "v1",
                "page": {"hasMore": True, "nextCursor": "next"},
            },
            {"items": [100], "viewSnapshot": "v1", "page": {"hasMore": False}},
        ]
        with patch.object(api, "request", side_effect=responses) as read:
            self.assertEqual(len(api.pages("/v1/eval-experiments/e/members")), 101)
            self.assertIn("cursor=next", read.call_args.args[1])
        responses[1]["viewSnapshot"] = "v2"
        with (
            patch.object(api, "request", side_effect=responses),
            self.assertRaises(h.Rejected),
        ):
            api.pages("/v1/eval-experiments/e/members")


if __name__ == "__main__":
    unittest.main(verbosity=2)
