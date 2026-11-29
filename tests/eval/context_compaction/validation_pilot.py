"""Small source-backed OpenAPI pilot; reuse production parsers and native Eval records.

This module prepares public source bytes and independently checks an exact final
artifact. The private operational consumer owns API credentials and dispatch.
"""

from __future__ import annotations

import ast
import io
import json
import re
import zipfile
from pathlib import Path

import harness as h
from contractor_runtime.toolsets.openapi.tools import (
    _parse_document,
    _reference_only_component,
    _validate_document,
)

ROOT = Path(__file__).with_name("validation_pilot")
ARMS = {"none": "validation-pilot-none@1", "repair": "validation-pilot-repair@1"}
INPUTS = {
    "source": "application/zip",
    "dependency_report": "text/markdown",
    "project_report": "text/markdown",
}
HTTP_METHODS = frozenset(
    {"get", "put", "post", "delete", "patch", "options", "head", "trace"}
)
MAX_TRACE_BYTES = 16 * 1024 * 1024
MAX_SPANS = 4096
MAX_VALIDATIONS = 64
IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")


def source_archive() -> bytes:
    """A deterministic ZIP, not an installed or deployed application."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted((ROOT / "source").iterdir()):
            item = zipfile.ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100600 << 16
            archive.writestr(item, path.read_bytes())
    return output.getvalue()


def public_inputs() -> dict[str, bytes]:
    return {
        "source": source_archive(),
        "dependency_report": (ROOT / "dependency-report.md").read_bytes(),
        "project_report": (ROOT / "project-report.md").read_bytes(),
    }


def source_routes() -> set[tuple[str, str]]:
    """Read only this fixed fixture's ordinary FastAPI route decorators."""
    routes = set()
    tree = ast.parse((ROOT / "source/app.py").read_text())
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and isinstance(decorator.func.value, ast.Name)
                and decorator.func.value.id == "app"
                and decorator.func.attr in HTTP_METHODS
                and len(decorator.args) == 1
                and isinstance(decorator.args[0], ast.Constant)
                and isinstance(decorator.args[0].value, str)
            ):
                routes.add((decorator.func.attr, decorator.args[0].value))
    if not routes:
        raise RuntimeError("pilot fixture contains no source routes")
    return routes


def scorer_digest() -> str:
    """Pin the actual scorer, source, domain parser and Go validator closure."""
    files = [
        Path(__file__),
        h.ROOT / "harness.py",
        h.ROOT / "openapivalidator/main.go",
        h.REPO / "runtime/src/contractor_runtime/toolsets/openapi/tools.py",
        h.REPO / "runtime/src/contractor_runtime/toolsets/openapi/models.py",
        h.REPO / "runtime/src/contractor_runtime/toolsets/openapi/yaml_scalars.py",
        h.REPO / "go.mod",
        h.REPO / "go.sum",
        *sorted(p for p in ROOT.rglob("*") if p.is_file()),
    ]
    return h.digest(b"\0".join(path.read_bytes() for path in files))


def source_provenance(document: dict) -> bool:
    allowed = {p.name for p in (ROOT / "source").iterdir() if p.suffix == ".py"}
    groups = [item.get("x-path-files") for item in document["paths"].values()]
    for section, components in document.get("components", {}).items():
        if section.startswith("x-"):
            continue
        for component in components.values():
            if not _reference_only_component(component, document["openapi"]):
                groups.append(component.get("x-component-files"))
    # The production structural validator owns types, nonempty bounds and path
    # grammar; this check only joins its accepted evidence with this exact ZIP.
    return bool(groups) and all(set(group) <= allowed for group in groups)


def artifact_checks(raw: bytes | None, *, validator=h.valid_openapi) -> dict[str, bool]:
    checks = {
        "required_output": raw is not None,
        "strict_document": False,
        "domain_structure": False,
        "source_routes": False,
        "source_provenance": False,
        "source_status_codes": False,
        "no_invented_security": False,
    }
    if raw is None:
        return checks
    try:
        if len(raw) > h.MAX_DOCUMENT:
            return checks
        document = _parse_document(raw)
        checks["strict_document"] = True
        _validate_document(document, require_provenance=True)
        checks["domain_structure"] = validator(document)
        actual = {
            (method, path)
            for path, item in document["paths"].items()
            for method in item
            if method in HTTP_METHODS
        }
        checks["source_routes"] = actual == source_routes()
        checks["source_provenance"] = source_provenance(document)
        operations = [document["paths"][path][method] for method, path in actual]
        checks["source_status_codes"] = all(
            path in document["paths"]
            and method in document["paths"][path]
            and ("204" if method == "delete" else "200")
            in document["paths"][path][method]["responses"]
            for method, path in source_routes()
        )
        checks["no_invented_security"] = not document.get("security") and all(
            not operation.get("security") for operation in operations
        )
    except ValueError:
        # Only a domain rejection is quality failure. Validator build/transport
        # errors propagate to the operator instead of becoming a model failure.
        pass
    return checks


def trace_spans(
    directory: Path,
    run_id: str,
    stage_ids: set[str],
    *,
    max_bytes: int = MAX_TRACE_BYTES,
) -> list[dict]:
    if not 0 < max_bytes <= 128 * 1024 * 1024:
        raise ValueError("trace byte bound must be in1..128MiB")
    if IDENTITY.fullmatch(run_id) is None:
        raise ValueError("invalid pilot Run identity")
    if (directory / "collector-gap").exists():
        raise ValueError("collector coverage unavailable")
    paths = sorted((directory / "traces" / run_id).glob("*.json"))
    if not 0 < len(paths) <= MAX_SPANS:
        raise ValueError("trace evidence unavailable")
    size, spans, stages = 0, {}, {}
    for path in paths:
        size += path.stat().st_size
        if size > max_bytes:
            raise ValueError("pilot Run trace bound")
        document = json.loads(path.read_bytes())
        for resource in document.get("resourceSpans", []):
            labels = attributes(resource["resource"]["attributes"])
            if labels.get("contractor.run.id") != run_id:
                raise ValueError("foreign pilot trace evidence")
            stage = labels.get("contractor.stage_execution.id")
            if stage not in stage_ids:
                raise ValueError("foreign pilot Stage trace evidence")
            for scope in resource.get("scopeSpans", []):
                for span in scope.get("spans", []):
                    identity = (span["traceId"], span["spanId"])
                    if identity in spans and spans[identity] != span:
                        raise ValueError("conflicting pilot trace span")
                    if identity in stages and stages[identity] != stage:
                        raise ValueError("conflicting pilot span Stage")
                    spans[identity], stages[identity] = span, stage
                    if len(spans) > MAX_SPANS:
                        raise ValueError("pilot span bound")
    return [
        {**span, "_stageExecutionId": stages[identity]}
        for identity, span in spans.items()
    ]


def attributes(values: list) -> dict:
    return {item["key"]: item["value"].get("stringValue") for item in values}


def validation_records(spans: list[dict]) -> list[dict]:
    """Actual successful tool return values, never a model's Markdown claim."""
    records = []
    for span in spans:
        attrs = attributes(span.get("attributes", []))
        if (
            span.get("status", {}).get("code") != "STATUS_CODE_OK"
            or span["name"] != "contractor.worker.tool"
            or attrs.get("tool.name") != "validate_openapi"
        ):
            continue
        try:
            output = json.loads(attrs["contractor.output"])
            artifact = output["artifact"]
            if not all(
                isinstance(artifact.get(key), str)
                for key in ("namespace", "name", "revision")
            ):
                raise ValueError("invalid exact validation artifact")
            if not all(
                type(output.get(key)) is bool for key in ("valid", "validatorAvailable")
            ):
                raise ValueError("missing validation verdict")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("validation tool trace content unavailable") from error
        records.append(
            {
                "spanId": span["spanId"],
                "stageExecutionId": span.get("_stageExecutionId"),
                "traceId": span["traceId"],
                "finishedAtNs": int(span["endTimeUnixNano"]),
                "artifact": artifact,
                "valid": output["valid"],
                "validatorAvailable": output["validatorAvailable"],
                "validatorExecutionError": output.get("validatorExecutionError"),
                "structuralErrors": output.get("structuralErrors"),
                "issuesTruncated": output.get("issuesTruncated"),
            }
        )
        if len(records) > MAX_VALIDATIONS:
            raise ValueError("pilot validation observation bound")
    return sorted(records, key=lambda record: record["finishedAtNs"])


def final_validation_checks(
    records: list[dict], final_sha256: str | None
) -> dict[str, bool]:
    matching = [
        record
        for record in records
        if final_sha256 is not None and record.get("artifactSha256") == final_sha256
    ]
    last = matching[-1] if matching else {}
    return {
        "validation_observed_for_final": bool(matching),
        "validator_available": last.get("validatorAvailable") is True,
        "validator_valid": last.get("valid") is True
        and last.get("validatorExecutionError") is None
        and last.get("issuesTruncated") is False,
    }


def local_vacuum(raw: bytes) -> dict:
    """Use the same bounded deterministic validator owner without a model call."""
    import asyncio

    from contractor_runtime.toolsets.openapi.tools import _run_vacuum

    return asyncio.run(_run_vacuum(raw.decode("utf-8", errors="strict")))


def quality_status(checks: dict[str, bool | None]) -> str:
    """Artifact quality is independent of whether a model activated repair."""
    if any(value is False for value in checks.values()):
        return "fail"
    return "incomplete" if any(value is None for value in checks.values()) else "pass"


def changed_domain_mutations(spans: list[dict]) -> list[dict]:
    mutations = []
    for span in spans:
        attrs = attributes(span.get("attributes", []))
        name = attrs.get("tool.name", "")
        if (
            span.get("status", {}).get("code") != "STATUS_CODE_OK"
            or span["name"] != "contractor.worker.tool"
            or not name.startswith(
                ("set_openapi_", "upsert_openapi_", "remove_openapi_")
            )
        ):
            continue
        try:
            output = json.loads(attrs["contractor.output"])
        except (KeyError, ValueError):
            continue
        if output.get("changed") is True:
            mutations.append(
                {
                    "tool": name,
                    "stageExecutionId": span.get("_stageExecutionId"),
                    "finishedAtNs": int(span["endTimeUnixNano"]),
                    "artifact": output.get("artifact"),
                }
            )
    return mutations
