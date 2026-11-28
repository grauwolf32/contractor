"""Offline source/structure/trace checks for the separate ten-member domain pilot."""

import copy
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import validation_pilot as p


def document():
    result = {
        "openapi": "3.0.3",
        "info": {"title": "Widget fixture", "version": "1.0.0"},
        "paths": {},
    }
    for method, path in p.source_routes():
        item = result["paths"].setdefault(path, {"x-path-files": ["app.py"]})
        operation = {
            "operationId": method
            + path.replace("/", "_").replace("{", "").replace("}", ""),
            "responses": {
                "204" if method == "delete" else "200": {
                    "description": "Source response"
                }
            },
        }
        if "{widget_id}" in path:
            operation["parameters"] = [
                {
                    "name": "widget_id",
                    "in": "path",
                    "required": True,
                    "schema": {"type": "string"},
                }
            ]
        item[method] = operation
    return result


class ValidationPilotTests(unittest.TestCase):
    def test_archive_is_repeatable_and_contains_only_unexecuted_source(self):
        raw = p.source_archive()
        self.assertEqual(raw, p.source_archive())
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            self.assertEqual(archive.namelist(), ["app.py", "pyproject.toml"])
            self.assertEqual(
                archive.read("app.py"), (p.ROOT / "source/app.py").read_bytes()
            )
        self.assertEqual(len(p.source_routes()), 3)

    def test_structure_source_and_domain_validation_are_separate(self):
        good = document()
        self.assertTrue(
            all(
                p.artifact_checks(
                    json.dumps(good).encode(), validator=lambda _: True
                ).values()
            )
        )
        for change, failed in [
            (lambda d: d["paths"].pop("/health"), "source_routes"),
            (
                lambda d: d["paths"]["/health"].update({"x-path-files": ["fake.py"]}),
                "source_provenance",
            ),
            (
                lambda d: d.update(
                    {
                        "components": {
                            "securitySchemes": {
                                "Bad": {
                                    "type": "apiKey",
                                    "in": "path",
                                    "name": "id",
                                    "x-component-files": ["app.py"],
                                }
                            }
                        }
                    }
                ),
                "domain_structure",
            ),
        ]:
            with self.subTest(failed=failed):
                bad = copy.deepcopy(good)
                change(bad)
                self.assertFalse(
                    p.artifact_checks(
                        json.dumps(bad).encode(), validator=lambda _: True
                    )[failed]
                )
        checks = p.artifact_checks(json.dumps(good).encode(), validator=lambda _: False)
        self.assertTrue(checks["source_routes"])
        self.assertFalse(checks["domain_structure"])
        self.assertFalse(
            p.artifact_checks(b"paths: {}\npaths: {}\n")["strict_document"]
        )

    def test_existing_nonimplementation_file_is_not_route_evidence(self):
        bad = document()
        bad["paths"]["/health"]["x-path-files"] = ["pyproject.toml"]
        self.assertFalse(
            p.artifact_checks(json.dumps(bad).encode(), validator=lambda _: True)[
                "source_provenance"
            ]
        )
        bad = document()
        bad["paths"]["/health"]["get"]["responses"] = {
            "201": {"description": "Wrong status"}
        }
        self.assertFalse(
            p.artifact_checks(json.dumps(bad).encode(), validator=lambda _: True)[
                "source_status_codes"
            ]
        )

    def test_published_markdown_or_stale_validation_is_not_domain_pass(self):
        final = "sha256:" + "1" * 64
        record = {
            "artifactSha256": "sha256:" + "2" * 64,
            "valid": True,
            "validatorAvailable": True,
            "validatorExecutionError": None,
            "issuesTruncated": False,
        }
        self.assertFalse(any(p.final_validation_checks([record], final).values()))
        # Missing/stale tool activation does not invalidate a separately valid
        # artifact. Native quality and mechanism observations have distinct scope.
        self.assertEqual(p.quality_status({"artifact": True, "vacuum": True}), "pass")
        self.assertEqual(
            p.quality_status({"artifact": True, "vacuum": None}), "incomplete"
        )
        record["artifactSha256"] = final
        self.assertTrue(all(p.final_validation_checks([record], final).values()))
        record["validatorAvailable"] = False
        self.assertFalse(
            p.final_validation_checks([record], final)["validator_available"]
        )
        record["validatorAvailable"] = True
        record["validatorExecutionError"] = "Execution failure"
        self.assertFalse(p.final_validation_checks([record], final)["validator_valid"])

    def test_tool_trace_requires_actual_closed_output_and_exact_artifact(self):
        output = {
            "artifact": {
                "namespace": "openapi",
                "name": "openapi",
                "revision": "exact",
            },
            "valid": True,
            "validatorAvailable": True,
            "validatorExecutionError": None,
            "issuesTruncated": False,
        }
        span = {
            "traceId": "t",
            "spanId": "s",
            "name": "contractor.worker.tool",
            "endTimeUnixNano": "1",
            "status": {"code": "STATUS_CODE_OK"},
            "attributes": [
                {"key": "tool.name", "value": {"stringValue": "validate_openapi"}},
                {
                    "key": "contractor.output",
                    "value": {"stringValue": json.dumps(output)},
                },
            ],
        }
        self.assertEqual(len(p.validation_records([span])), 1)
        span["attributes"][1]["value"]["stringValue"] = (
            '{"truncated":true,"preview":"valid"}'
        )
        with self.assertRaises(ValueError):
            p.validation_records([span])
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "traces/run-test"
            target.mkdir(parents=True)
            (target / "one.json").write_text(
                json.dumps(
                    {
                        "resourceSpans": [
                            {
                                "resource": {
                                    "attributes": [
                                        {
                                            "key": "contractor.run.id",
                                            "value": {"stringValue": "other"},
                                        }
                                    ]
                                },
                                "scopeSpans": [],
                            }
                        ]
                    }
                )
            )
            with self.assertRaises(ValueError):
                p.trace_spans(Path(directory), "run-test", {"stage-test"})


if __name__ == "__main__":
    unittest.main()
