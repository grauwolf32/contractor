from __future__ import annotations

import json
import re
import ssl
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fakes.private_codec import encode_private
from jsonschema import Draft202012Validator
from private_schemas import private_schemas, private_validator
from pydantic import BaseModel, ValidationError
from referencing import Registry, Resource

from contractor_runtime.contracts.allocation import (
    AbortAllocationRequest,
    AllocationSpec,
    FinalizeAllocationRequest,
    ReleaseAllocationRequest,
)
from contractor_runtime.contracts.artifacts import (
    ArtifactListResult,
    ArtifactMetadataResult,
    ArtifactReadResult,
)
from contractor_runtime.contracts.base import (
    ID_PATTERN,
    VERSION_PATTERN,
    WorkerSessionMode,
    json_byte_size,
)
from contractor_runtime.contracts.codec import PrivateProtocolDecodeError, decode_private
from contractor_runtime.contracts.planner import PlannerOperation, PlannerOperationResult
from contractor_runtime.contracts.registration import (
    AgentHeartbeat,
    AgentRegistration,
    AgentRegistrationResponse,
    HeartbeatResponse,
)
from contractor_runtime.contracts.reports import AllocationFinalResponse, RuntimeReport
from contractor_runtime.contracts.result_feedback import (
    MAX_CHECK_BYTES,
    MAX_FEEDBACK_BYTES,
    ResultArtifactCheck,
    ResultArtifactFeedback,
)
from contractor_runtime.contracts.settings import (
    GatewayFailureSignature,
    GatewayFailureSignatures,
    ModelPolicyRef,
    ResolvedAgentTemplate,
    ResolvedRuntimeConfigProvenance,
    RuntimeSettings,
)
from contractor_runtime.contracts.shared_config import SharedConfig
from contractor_runtime.contracts.worker import (
    AgentStateSnapshot,
    StageContentRequest,
    WorkerCompletion,
    WorkerModelResult,
)
from contractor_runtime.contracts.workspace import AllocationWorkspaceSpec, WorkspaceCapabilities
from contractor_runtime.digests import (
    _agent_template_digest,
)

FIXTURES = Path(__file__).parents[2] / "api" / "testdata" / "v1alpha1"


def test_shared_result_artifact_feedback():
    fixture = json.loads((FIXTURES / "result-artifact-feedback-cases.json").read_text())
    assert fixture["checkBytes"] == MAX_CHECK_BYTES
    assert fixture["feedbackBytes"] == MAX_FEEDBACK_BYTES
    for cases, model in [("checks", ResultArtifactCheck), ("feedback", ResultArtifactFeedback)]:
        for case in fixture[cases]:
            if case["valid"]:
                model.model_validate(case["value"])
            else:
                with pytest.raises(ValidationError):
                    model.model_validate(case["value"])
    ref = {"namespace": "builder", "name": "report", "revision": "v1"}
    slots = [{"slot": f"slot-{i}", "artifact": ref} for i in range(fixture["maxRefs"] + 1)]
    with pytest.raises(ValidationError):
        ResultArtifactCheck.model_validate({"artifacts": slots})
    ResultArtifactCheck.model_validate({"artifacts": slots[:-1]})


# api/testdata/v1alpha1/index.json assigns every fixture a message type, its
# JSON Schema and the rejections applicable to each implementation.
INDEX = json.loads((FIXTURES / "index.json").read_text(encoding="utf-8"))
MODELS: dict[str, type[BaseModel]] = {
    model.__name__: model
    for model in (
        AbortAllocationRequest,
        AgentHeartbeat,
        AgentRegistration,
        AgentRegistrationResponse,
        SharedConfig,
        AgentStateSnapshot,
        AllocationFinalResponse,
        AllocationSpec,
        AllocationWorkspaceSpec,
        ArtifactListResult,
        ArtifactMetadataResult,
        ArtifactReadResult,
        FinalizeAllocationRequest,
        HeartbeatResponse,
        ReleaseAllocationRequest,
        ResolvedRuntimeConfigProvenance,
        RuntimeReport,
        RuntimeSettings,
        StageContentRequest,
        PlannerOperation,
        PlannerOperationResult,
        WorkerCompletion,
        WorkspaceCapabilities,
    )
}

# Index types the Runtime deliberately does not decode, each with its reason.
# Every other index type must have a model above, or the suite fails instead of
# silently skipping its fixtures.
GO_ONLY_TYPES: dict[str, str] = {
    "ResolvedLLMGatewayConfig": (
        "the resolved Gateway body stays on the Go Server; the Runtime receives only "
        "the LLMGatewayConfigRef and the effective RuntimeSettings failure signatures"
    ),
}

DECODE_ERROR_CASES: dict[str, tuple[type[BaseModel], str]] = {
    name: (MODELS[entry["type"]], entry["reason"])
    for name, entry in INDEX["invalid"].items()
    if "reason" in entry and entry["type"] in MODELS
}

VALID_MODELS: dict[str, type[BaseModel]] = {
    name: MODELS[entry["type"]] for name, entry in INDEX["valid"].items() if entry["type"] in MODELS
}

INVALID_MODELS: dict[str, type[BaseModel]] = {
    name: MODELS[entry["type"]]
    for name, entry in INDEX["invalid"].items()
    if entry.get("strict") and entry["type"] in MODELS
}


def test_shared_execution_error_message_byte_bounds() -> None:
    cases = json.loads((FIXTURES / "execution-error-cases.json").read_text())["cases"]
    assert cases
    for filename, pointers in (
        (
            "allocation-final-response.json",
            ["/report/worker/errors/0/message", "/report/worker/toolCalls/0/error/message"],
        ),
        (
            "agent-state-snapshot.json",
            ["/state/metrics/errors/0/message", "/state/metrics/toolCalls/0/error/message"],
        ),
    ):
        base = json.loads((FIXTURES / "valid" / filename).read_text())
        schema = private_validator(INDEX["valid"][filename]["schema"])
        model = VALID_MODELS[filename]
        for case in cases:
            message = case["unit"] * case["count"] + case["suffix"]
            assert len(message.encode("utf-8")) == case["bytes"]
            for pointer in pointers:
                document = deepcopy(base)
                target = document
                tokens = pointer.strip("/").split("/")
                for token in tokens[:-1]:
                    target = target[int(token)] if isinstance(target, list) else target[token]
                target[tokens[-1]] = message
                label = (filename, pointer, case["name"])
                try:
                    model.model_validate_json(json.dumps(document))
                except ValidationError:
                    accepted = False
                else:
                    accepted = True
                assert (schema.is_valid(document), accepted) == (case["valid"], case["valid"]), (
                    label
                )


def test_shared_execution_argument_json_byte_bounds() -> None:
    cases = json.loads((FIXTURES / "execution-error-cases.json").read_text())["argumentCases"]
    assert cases
    for filename in ("allocation-final-response.json", "agent-state-snapshot.json"):
        for case in cases:
            document = json.loads((FIXTURES / "valid" / filename).read_text())
            arguments = {"path": case["unit"] * case["count"] + case["suffix"]}
            assert json_byte_size(arguments) == case["bytes"]
            report = (
                document["report"]["worker"]
                if filename.startswith("allocation")
                else document["state"]["metrics"]
            )
            report["toolCalls"][0]["arguments"] = arguments
            try:
                VALID_MODELS[filename].model_validate_json(json.dumps(document))
            except ValidationError:
                accepted = False
            else:
                accepted = True
            assert accepted == case["valid"], (filename, case["name"])


def test_shared_execution_metric_integer_bounds() -> None:
    """The model rejects exactly the report integers the schema and Server reject."""

    document = json.loads((FIXTURES / "execution-metric-integer-cases.json").read_text())
    filename, cases = document["fixture"], document["cases"]
    assert {case["valid"] for case in cases} == {True, False}
    schema = private_validator(INDEX["valid"][filename]["schema"])
    model = VALID_MODELS[filename]
    for case in cases:
        report = json.loads((FIXTURES / "valid" / filename).read_text())
        for pointer, value in case["set"].items():
            target = report
            tokens = pointer.strip("/").split("/")
            for token in tokens[:-1]:
                target = target[int(token)] if isinstance(target, list) else target[token]
            target[tokens[-1]] = value
        try:
            decode_private(model, json.dumps(report, separators=(",", ":")).encode())
        except PrivateProtocolDecodeError:
            accepted = False
        else:
            accepted = True
        assert (schema.is_valid(report), accepted) == (case["valid"], case["valid"]), case["name"]


def test_shared_model_token_usage() -> None:
    from contractor_runtime.contracts.reports import ExecutionMetrics

    fixture = json.loads((FIXTURES.parent / "llm-model-usage.json").read_text())
    for case in fixture["cases"]:
        metrics = {**fixture["metrics"], "phaseModels": case["models"]}
        if case["valid"]:
            observed = ExecutionMetrics.model_validate(metrics)
            assert observed.phase_models == case["models"]
            assert observed.prompt_cache["main"].cached_input_tokens == 720
        else:
            with pytest.raises(ValidationError):
                ExecutionMetrics.model_validate(metrics)


def test_shared_llm_cost_cases() -> None:
    from contractor_runtime.llm.cost import normalize_usd, response_cost

    cases = json.loads((FIXTURES / "llm-cost-cases.json").read_text())
    for case in cases["normalization"]:
        assert normalize_usd(case["raw"]) == case["amount"], case
    for case in cases["observations"]:
        expected = None if case["amount"] is None else (case["source"], case["amount"])
        assert response_cost(case["model"], case["headers"], case["body"].encode()) == expected
    filename = "allocation-final-response.json"
    schema = private_validator(INDEX["valid"][filename]["schema"])
    for case in cases["reports"]:
        report = json.loads((FIXTURES / "valid" / filename).read_text())
        metrics = report["report"]["worker"]["metrics"]
        metrics["llmCost"] = case["cost"]
        if not case.get("withSummarizer"):
            del metrics["summarizer"]
        if case.get("omitDirect"):
            del metrics["modelCalls"]
        if "modelCalls" in case:
            metrics["modelCalls"] = case["modelCalls"]
        try:
            decode_private(VALID_MODELS[filename], json.dumps(report).encode())
        except PrivateProtocolDecodeError:
            accepted = False
        else:
            accepted = True
        assert accepted == case["valid"], case["name"]
        assert schema.is_valid(report) == case.get("schemaValid", case["valid"]), case["name"]


def test_shared_stage_content_request_does_not_expose_session_controls() -> None:
    assert {
        "session",
        "session_id",
        "session_mode",
        "worker_session_mode",
    }.isdisjoint(StageContentRequest.model_fields)


FIXTURE_SCHEMAS = {
    Path(name).stem: entry["schema"]
    for kind in ("valid", "invalid")
    for name, entry in INDEX[kind].items()
    if "schema" in entry
}


@pytest.mark.parametrize(("filename", "model"), VALID_MODELS.items())
def test_shared_valid_golden_fixture_round_trip(filename: str, model: type[BaseModel]) -> None:
    raw = (FIXTURES / "valid" / filename).read_text(encoding="utf-8")
    value = model.model_validate_json(raw)
    encoded = value.model_dump_json(by_alias=True, exclude_none=True)
    assert json.loads(encoded) == json.loads(raw)
    if filename == "stage-content-request.json":
        assert StageContentRequest.model_validate(json.loads(raw)).deadline == value.deadline


@pytest.mark.parametrize("owner", ["httpProxy", "caido"])
def test_shared_runtime_settings_ca_bundle_count_and_field_parity(owner: str) -> None:
    base = json.loads(
        (FIXTURES / "valid" / "runtime-settings-combined.json").read_text(encoding="utf-8")
    )
    fixture = json.loads(
        (FIXTURES / "valid" / "runtime-settings-ca-bundle.json").read_text(encoding="utf-8")
    )
    certificate = fixture["httpProxy"]["caBundlePem"]
    for count in (1, 2, 8):
        base[owner]["caBundlePem"] = certificate * count
        assert RuntimeSettings.model_validate(base)
    for invalid in (
        certificate * 9,
        "Bag Attributes\n" + certificate,
        certificate + "subject=CN=fixture\n" + certificate,
        "# PRIVATE KEY\n" + certificate,
        certificate.replace(
            "-----BEGIN CERTIFICATE-----\n",
            "-----BEGIN CERTIFICATE-----\nProc-Type: 4,ENCRYPTED\n",
            1,
        ),
    ):
        base[owner]["caBundlePem"] = invalid
        with pytest.raises(ValidationError):
            RuntimeSettings.model_validate(base)


@pytest.mark.parametrize(("filename", "model"), INVALID_MODELS.items())
def test_shared_invalid_golden_fixture_is_rejected(filename: str, model: type[BaseModel]) -> None:
    raw = (FIXTURES / "invalid" / filename).read_text(encoding="utf-8")
    with pytest.raises(ValidationError):
        model.model_validate_json(raw)
    if filename == "stage-content-request-naive-deadline.json":
        with pytest.raises(ValidationError):
            StageContentRequest.model_validate(json.loads(raw))


def test_shared_worker_model_result_is_strict_and_runtime_internal() -> None:
    result = WorkerModelResult.model_validate(
        {"subtaskId": "1.1", "result": "Completed the assigned analysis."}
    )
    assert result.model_dump(by_alias=True) == {
        "subtaskId": "1.1",
        "result": "Completed the assigned analysis.",
    }

    for invalid in (
        {"subtaskId": "1.1", "result": "done", "outcome": "succeeded"},
        {"subtaskId": "with space", "result": "done"},
        {"subtaskId": "1", "result": "   "},
        {"subtaskId": "1", "result": "é" * 32769},
    ):
        with pytest.raises(ValidationError):
            WorkerModelResult.model_validate(invalid)


def test_shared_worker_completion_rejects_nested_authority_and_inconsistent_observations() -> None:
    baseline = json.loads(
        (FIXTURES / "valid" / "worker-completion-success.json").read_text(encoding="utf-8")
    )

    candidates: list[dict[str, Any]] = []

    zero_revision = json.loads(json.dumps(baseline))
    zero_revision["stateRevision"] = 0
    candidates.append(zero_revision)

    unversioned = json.loads(json.dumps(baseline))
    del unversioned["result"]["artifacts"]["report"]["revision"]
    candidates.append(unversioned)

    reserved = json.loads(json.dumps(baseline))
    reserved["result"]["artifacts"]["report"]["name"] = "memory.note"
    candidates.append(reserved)

    invalid_count = json.loads(json.dumps(baseline))
    invalid_count["result"]["observations"]["tools"]["read_file"] = {
        "calls": 1,
        "failures": 2,
    }
    candidates.append(invalid_count)

    missing_unread = json.loads(json.dumps(baseline))
    del missing_unread["result"]["observations"]["workspace"]["unreadFiles"]
    candidates.append(missing_unread)

    false_positive_truncation = json.loads(json.dumps(baseline))
    false_positive_truncation["result"]["observations"]["workspace"]["filesReadTruncated"] = True
    false_positive_truncation["result"]["observations"]["truncated"] = True
    candidates.append(false_positive_truncation)

    model_outcome = json.loads(json.dumps(baseline))
    model_outcome["result"]["outcome"] = "succeeded"
    candidates.append(model_outcome)

    for candidate in candidates:
        with pytest.raises(ValidationError):
            WorkerCompletion.model_validate(candidate)


WORKER_COMPLETION_INTEGERS: dict[str, Any] = {
    "stateRevision": lambda value, n: value.update(stateRevision=n),
    "tool calls": lambda value, n: value["result"]["observations"]["tools"].update(
        grep={"calls": n, "failures": 0}
    ),
    "tool failures": lambda value, n: value["result"]["observations"]["tools"].update(
        grep={"calls": n, "failures": n}
    ),
    "scopedFiles": lambda value, n: value["result"]["observations"]["workspace"].update(
        scopedFiles=n
    ),
    "discoveredFiles": lambda value, n: value["result"]["observations"]["workspace"].update(
        discoveredFiles=n
    ),
    "readFiles": lambda value, n: (
        value["result"]["observations"]["workspace"].update(readFiles=n, filesReadTruncated=True),
        value["result"]["observations"].update(truncated=True),
    ),
    "matchedFiles": lambda value, n: value["result"]["observations"]["workspace"].update(
        matchedFiles=n
    ),
    "modifiedFiles": lambda value, n: value["result"]["observations"]["workspace"].update(
        modifiedFiles=n
    ),
    "unreadFiles": lambda value, n: value["result"]["observations"]["workspace"].update(
        scopedFiles=n, unreadFiles=n
    ),
}


@pytest.mark.parametrize("member", WORKER_COMPLETION_INTEGERS)
def test_shared_worker_completion_integers_stay_within_the_exact_range(member: str) -> None:
    """Every WorkerCompletion integer crosses the A2A DataPart as a double (WRK-R164)."""

    baseline = json.loads(
        (FIXTURES / "valid" / "worker-completion-success.json").read_text(encoding="utf-8")
    )
    validator = private_validator("worker-completion.schema.json")
    for integer, valid in ((2**53 - 1, True), (2**53, False)):
        value = deepcopy(baseline)
        WORKER_COMPLETION_INTEGERS[member](value, integer)
        assert bool(list(validator.iter_errors(value))) is not valid
        if valid:
            WorkerCompletion.model_validate(value)
        else:
            with pytest.raises(ValidationError):
                WorkerCompletion.model_validate(value)


@pytest.mark.parametrize(
    ("valid_path", "invalid_path"),
    [
        ("/".join(["d"] * 31 + ["f"]), "/".join(["d"] * 32 + ["f"])),
        ("a" * 1024, "a" * 1025),
    ],
)
def test_shared_worker_completion_read_path_bounds_and_omitted_detail(
    valid_path: str, invalid_path: str
) -> None:
    baseline = json.loads(
        (FIXTURES / "valid" / "worker-completion-success.json").read_text(encoding="utf-8")
    )
    workspace = baseline["result"]["observations"]["workspace"]
    workspace["filesRead"] = [valid_path]
    workspace["readFiles"] = 1
    assert WorkerCompletion.model_validate(baseline).result is not None

    workspace["filesRead"] = [invalid_path]
    with pytest.raises(ValidationError):
        WorkerCompletion.model_validate(baseline)

    workspace["filesRead"] = []
    workspace["filesReadTruncated"] = True
    baseline["result"]["observations"]["truncated"] = True
    assert WorkerCompletion.model_validate(baseline).result is not None
    schema_root = FIXTURES.parents[1] / "v1alpha1"
    schemas = [json.loads(path.read_text()) for path in schema_root.glob("*.schema.json")]
    registry = Registry().with_resources(
        (schema["$id"], Resource.from_contents(schema)) for schema in schemas
    )
    worker_schema = next(
        schema for schema in schemas if schema["$id"].endswith("worker-completion.schema.json")
    )
    Draft202012Validator(worker_schema, registry=registry).validate(baseline)


def test_shared_agent_state_snapshot_rejects_missing_or_untyped_nested_state() -> None:
    baseline = json.loads(
        (FIXTURES / "valid" / "agent-state-snapshot.json").read_text(encoding="utf-8")
    )
    candidates: list[dict[str, Any]] = []

    missing_counter = json.loads(json.dumps(baseline))
    del missing_counter["state"]["currentInvocation"]["metrics"]["modelCalls"]
    candidates.append(missing_counter)

    unknown_workspace_fact = json.loads(json.dumps(baseline))
    unknown_workspace_fact["state"]["lastCompletedInvocation"]["workspace"]["source"] = (
        "recognizable-source-secret"
    )
    candidates.append(unknown_workspace_fact)

    wrong_phase = json.loads(json.dumps(baseline))
    wrong_phase["state"]["currentInvocation"]["phase"] = "succeeded"
    candidates.append(wrong_phase)

    missing_tool_flag = json.loads(json.dumps(baseline))
    del missing_tool_flag["state"]["metrics"]["toolCalls"][0]["argumentsTruncated"]
    candidates.append(missing_tool_flag)

    oversized_duration = json.loads(json.dumps(baseline))
    oversized_duration["state"]["metrics"]["toolCalls"][0]["durationMs"] = 2**64
    candidates.append(oversized_duration)

    for candidate in candidates:
        with pytest.raises(ValidationError):
            AgentStateSnapshot.model_validate_json(json.dumps(candidate))


@pytest.mark.parametrize(("filename", "model"), VALID_MODELS.items())
def test_shared_private_valid_fixture_is_shared_canonical_json(
    filename: str, model: type[BaseModel]
) -> None:
    raw = (FIXTURES / "valid" / filename).read_bytes().strip()
    value = decode_private(model, raw)
    assert encode_private(value) == raw


@pytest.mark.parametrize(("filename", "case"), DECODE_ERROR_CASES.items())
def test_shared_private_invalid_fixture_has_safe_reason(
    filename: str, case: tuple[type[BaseModel], str]
) -> None:
    model, reason = case
    raw = (FIXTURES / "invalid" / filename).read_bytes()
    with pytest.raises(PrivateProtocolDecodeError) as failure:
        decode_private(model, raw)
    assert failure.value.reason == reason
    rendered = f"{failure.value!s} {failure.value!r}"
    for canary in (
        "recognizable-secret-canary",
        "recognizable-provenance-secret",
        "proxy-password-canary",
        "proxy-bearer-canary",
        "unknown-secret-adapter",
        "caido-invalid-secret-canary",
    ):
        assert canary not in rendered


def test_shared_private_allocation_composes_and_redacts_settings() -> None:
    value = json.loads((FIXTURES / "valid" / "allocation-spec.json").read_text())
    value["runtimeSettings"] = json.loads(
        (FIXTURES / "valid" / "runtime-settings-combined.json").read_text()
    )
    value["resolvedRuntimeConfigProvenance"] = json.loads(
        (FIXTURES / "valid" / "runtime-provenance.json").read_text()
    )
    allocation = decode_private(AllocationSpec, json.dumps(value))
    canonical = encode_private(allocation)
    decode_private(AllocationSpec, canonical)
    rendered = f"{allocation.runtime_settings!s} {allocation.runtime_settings!r}"
    for secret in (
        "gateway-secret",
        "telemetry-secret",
        "proxy-bearer-secret",
        "caido-bearer-secret",
    ):
        assert secret not in rendered
        assert secret.encode() in canonical


def test_shared_runtime_settings_repr_is_redacted_but_json_is_wire_usable() -> None:
    token = "recognizable-secret-token"
    settings = RuntimeSettings.model_validate(
        {
            "llmGatewayUrl": "https://gateway.example/v1",
            "llmGatewayToken": token,
            "artifactApiUrl": "https://server.example",
            "requestTimeoutSeconds": 30,
        }
    )
    assert token not in repr(settings)
    assert token not in str(settings)
    assert json.loads(settings.model_dump_json(by_alias=True))["llmGatewayToken"] == token


def test_shared_runtime_settings_unauthenticated_gateway_omits_the_token() -> None:
    unauthenticated = {
        "llmGatewayUrl": "http://127.0.0.1:4000/v1",
        "artifactApiUrl": "https://server.example",
        "requestTimeoutSeconds": 30,
    }
    assert RuntimeSettings.model_validate(unauthenticated).llm_gateway_token is None
    with pytest.raises(ValidationError, match="unauthenticated Gateway omits llmGatewayToken"):
        RuntimeSettings.model_validate({**unauthenticated, "llmGatewayToken": ""})


@pytest.mark.parametrize(
    "char,valid",
    [
        ("\x00", False),
        ("\u200b", False),
        ("\ufeff", False),
        ("\u00ad", False),
        ("\ue000", False),
        ("\ud800", False),
        ("\u0378", True),
    ],
)
def test_shared_gateway_failure_signature_unicode_categories(char: str, valid: bool) -> None:
    data = {"status": 400, "messageEquals": "Model" + char + " unavailable"}
    if valid:
        assert GatewayFailureSignature.model_validate(data).message_equals == data["messageEquals"]
    else:
        with pytest.raises(ValidationError, match="text is invalid"):
            GatewayFailureSignature.model_validate(data)


def test_shared_runtime_settings_failure_signatures_require_gateway_url() -> None:
    signatures = {"modelUnavailable": [{"status": 404, "messageEquals": "gone"}]}
    settings = RuntimeSettings.model_validate(
        {
            "llmGatewayUrl": "http://127.0.0.1:4000/v1",
            "llmGatewayFailureSignatures": signatures,
            "artifactApiUrl": "https://server.example",
            "requestTimeoutSeconds": 30,
        }
    )
    assert settings.llm_gateway_failure_signatures is not None
    assert settings.llm_gateway_failure_signatures.model_unavailable[0].message_equals == "gone"
    with pytest.raises(ValidationError):
        RuntimeSettings.model_validate(
            {
                "llmGatewayFailureSignatures": signatures,
                "artifactApiUrl": "https://server.example",
                "requestTimeoutSeconds": 30,
            }
        )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("maxOutputTokens", 0),
        ("maxModelCalls", 0),
        ("maxModelCalls", 1001),
        ("maxToolCalls", -1),
        ("maxToolCalls", 10001),
        ("maxTotalTokens", 0),
        ("maxTotalTokens", 100000001),
    ],
)
def test_shared_worker_budget_wire_fields_are_required_and_bounded(
    field: str, invalid: int
) -> None:
    raw = json.loads((FIXTURES / "valid" / "allocation-spec.json").read_text())
    for policy_path in (("modelPolicy",),):
        missing = json.loads(json.dumps(raw))
        policy: dict[str, Any] = missing
        for component in policy_path:
            policy = policy[component]
        del policy[field]
        with pytest.raises(ValidationError):
            AllocationSpec.model_validate_json(json.dumps(missing))

        invalid_value = json.loads(json.dumps(raw))
        policy = invalid_value
        for component in policy_path:
            policy = policy[component]
        policy[field] = invalid
        with pytest.raises(ValidationError):
            AllocationSpec.model_validate_json(json.dumps(invalid_value))


def test_shared_worker_policy_rejects_planner_only_limit() -> None:
    raw = json.loads((FIXTURES / "valid" / "allocation-spec.json").read_text())
    raw["modelPolicy"]["maxWorkerCalls"] = 1
    with pytest.raises(ValidationError, match="incompatible with adk@1 Worker"):
        AllocationSpec.model_validate_json(json.dumps(raw))


def test_shared_agent_template_skill_refs_are_strict_and_empty_wire_is_compatible() -> None:
    allocation = json.loads((FIXTURES / "valid" / "allocation-spec.json").read_text())
    raw = allocation["agentTemplate"]

    omitted = ResolvedAgentTemplate.model_validate(raw)
    explicit_empty = ResolvedAgentTemplate.model_validate({**raw, "skills": []})
    assert "skills" not in omitted.model_dump(by_alias=True)
    assert "skills" not in explicit_empty.model_dump(by_alias=True)

    valid = ResolvedAgentTemplate.model_validate(
        {
            **raw,
            "skills": [
                {"namespace": "skills", "name": "analysis2"},
                {"namespace": "skills", "name": "review"},
            ],
        }
    )
    assert [skill.name for skill in valid.skills] == ["analysis2", "review"]

    for skills in (
        [{"namespace": "other", "name": "review"}],
        [{"namespace": "skills", "name": "Review"}],
        [{"namespace": "skills", "name": "review", "revision": "rev-1"}],
        [
            {"namespace": "skills", "name": "review"},
            {"namespace": "skills", "name": "review"},
        ],
        [
            {"namespace": "skills", "name": "review"},
            {"namespace": "skills", "name": "analysis2"},
        ],
    ):
        with pytest.raises(ValidationError):
            ResolvedAgentTemplate.model_validate({**raw, "skills": skills})


def test_shared_nonempty_agent_template_skill_digest_matches_go() -> None:
    allocation = AllocationSpec.model_validate_json(
        (FIXTURES / "valid" / "allocation-spec-skills.json").read_text()
    )
    assert _agent_template_digest(allocation.agent_template) == allocation.agent_template.ref.digest


def test_shared_agent_template_skills_reserve_native_names_and_require_tool_budget() -> None:
    allocation = json.loads((FIXTURES / "valid" / "allocation-spec.json").read_text())
    raw = allocation["agentTemplate"]
    skill = [{"namespace": "skills", "name": "review"}]

    collision = json.loads(json.dumps(raw))
    collision["skills"] = skill
    collision["toolsets"][0]["tools"][0] = "load_skill"
    with pytest.raises(ValidationError, match="reserved by Agent Skills"):
        ResolvedAgentTemplate.model_validate(collision)

    unbudgeted = json.loads((FIXTURES / "valid" / "allocation-spec-skills.json").read_text())
    unbudgeted["agentTemplate"]["toolsets"] = []
    del unbudgeted["modelPolicy"]["maxToolCalls"]
    with pytest.raises(ValidationError, match="incompatible with adk@1 Worker"):
        AllocationSpec.model_validate_json(json.dumps(unbudgeted))


CA_BUNDLE_CASES = json.loads((FIXTURES / "ca-bundle-cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("owner", ["httpProxy", "caido"])
@pytest.mark.parametrize(
    ("valid", "case"),
    [(True, case) for case in CA_BUNDLE_CASES["valid"]]
    + [(False, case) for case in CA_BUNDLE_CASES["invalid"]],
    ids=lambda value: value["name"] if isinstance(value, dict) else str(value),
)
def test_shared_ca_bundle_cases_match_server_grammar(
    owner: str, valid: bool, case: dict[str, str]
) -> None:
    base = json.loads(
        (FIXTURES / "valid" / "runtime-settings-combined.json").read_text(encoding="utf-8")
    )
    base[owner]["caBundlePem"] = case["value"]
    if not valid:
        with pytest.raises(ValidationError):
            RuntimeSettings.model_validate(base)
        return
    assert RuntimeSettings.model_validate(base)
    # Adapters load the whole accepted bundle at once; the grammar must keep that working.
    ssl.create_default_context().load_verify_locations(cadata=case["value"])


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.pop("resolvedSkills"),
        lambda value: value["resolvedSkills"].append(value["resolvedSkills"][1].copy()),
        lambda value: value["resolvedSkills"].__setitem__(1, value["resolvedSkills"][0].copy()),
        lambda value: value["resolvedSkills"].reverse(),
        lambda value: value["resolvedSkills"][0]["artifact"].pop("revision"),
        lambda value: value["resolvedSkills"][0]["artifact"].__setitem__("namespace", "other"),
        lambda value: value["resolvedSkills"][0]["artifact"].__setitem__("name", "review"),
        lambda value: value["resolvedSkills"][0].__setitem__("packageDigest", "sha256:ABC"),
    ],
)
def test_shared_allocation_resolved_skills_rejects_every_manifest_mismatch(mutation: Any) -> None:
    value = json.loads((FIXTURES / "valid" / "allocation-spec-skills.json").read_text())
    mutation(value)
    with pytest.raises(ValidationError):
        AllocationSpec.model_validate(value)


def test_shared_all_golden_files_have_an_assigned_model() -> None:
    valid_files = {path.name for path in (FIXTURES / "valid").glob("*.json")}
    invalid_files = {path.name for path in (FIXTURES / "invalid").glob("*.json")}
    assert valid_files == INDEX["valid"].keys()
    assert invalid_files == INDEX["invalid"].keys()
    for entry in INDEX["invalid"].values():
        assert entry.keys() & {"schema", "strict", "reason"}


def test_shared_every_index_type_has_a_runtime_model_or_a_go_only_reason() -> None:
    types = {entry["type"] for kind in ("valid", "invalid") for entry in INDEX[kind].values()}
    assert types - MODELS.keys() == GO_ONLY_TYPES.keys()
    assert MODELS.keys().isdisjoint(GO_ONLY_TYPES)
    assert all(reason.strip() for reason in GO_ONLY_TYPES.values())


def test_shared_gateway_failure_signatures_reject_permanent_code_with_trailing_newline() -> None:
    assert GatewayFailureSignatures.model_validate(
        {"permanentCodes": ["insufficient_quota"]}
    ).permanent_codes == ["insufficient_quota"]
    with pytest.raises(ValidationError, match="snake_case provider codes"):
        GatewayFailureSignatures.model_validate({"permanentCodes": ["insufficient_quota\n"]})


@pytest.mark.parametrize(
    ("filename", "message"),
    [
        ("llm-gateway-config-permanent-code-newline.json", "snake_case provider codes"),
        ("llm-gateway-config-signature-format-char.json", "text is invalid"),
        ("llm-gateway-config-signature-private-use.json", "text is invalid"),
        ("llm-gateway-config-signature-retryable-status.json", "status must be"),
        ("llm-gateway-config-signature-two-matchers.json", "exactly one of"),
    ],
)
def test_shared_gateway_failure_signatures_reject_the_shared_gateway_fixtures(
    filename: str, message: str
) -> None:
    # The Go-only Gateway fixtures carry the same signature body that
    # RuntimeSettings.llmGatewayFailureSignatures receives.
    fixture = json.loads((FIXTURES / "invalid" / filename).read_text(encoding="utf-8"))
    with pytest.raises(ValidationError, match=message):
        GatewayFailureSignatures.model_validate(fixture["failureSignatures"])


def test_shared_allocation_memory_namespace_matches_model_and_schema() -> None:
    cases = json.loads((FIXTURES / "memory-namespace-cases.json").read_text())
    baseline = (FIXTURES / "valid" / "allocation-spec.json").read_text()
    schema = private_validator("allocation.schema.json")
    for case in cases:
        candidate = json.loads(baseline)
        if not case.get("withoutTools"):
            candidate["agentTemplate"]["toolsets"] = [
                {"ref": {"toolsetId": "memory-tools", "version": "1"}, "tools": ["read_memory"]}
            ]
        if "value" in case:
            candidate["memoryNamespace"] = case["value"]
        assert schema.is_valid(candidate) == case["valid"], case["name"]
        if case["valid"]:
            allocation = AllocationSpec.model_validate_json(json.dumps(candidate))
            assert allocation.memory_namespace == case.get("value")
        else:
            with pytest.raises(ValidationError):
                AllocationSpec.model_validate_json(json.dumps(candidate))


def test_shared_allocation_run_metadata_label_cases_match_model_and_schema() -> None:
    cases = json.loads((FIXTURES / "run-metadata-label-cases.json").read_text())
    baseline = json.loads((FIXTURES / "valid" / "allocation-spec.json").read_text())
    schema_root = Path(__file__).parents[2] / "api" / "v1alpha1"
    schemas = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in schema_root.glob("*.schema.json")
    }
    registry = Registry().with_resources(
        [(schema["$id"], Resource.from_contents(schema)) for schema in schemas.values()]
    )
    validator = Draft202012Validator(schemas["allocation.schema.json"], registry=registry)

    for case in cases["valid"]:
        candidate = json.loads(json.dumps(baseline))
        candidate["runMetadataLabels"] = case["value"]
        allocation = AllocationSpec.model_validate_json(json.dumps(candidate))
        assert allocation.run_metadata_labels == dict(sorted(case["value"].items()))
        assert not list(validator.iter_errors(candidate)), case["name"]

    for case in cases["invalid"]:
        candidate = json.loads(json.dumps(baseline))
        if case.get("omit"):
            candidate.pop("runMetadataLabels")
        else:
            candidate["runMetadataLabels"] = case["value"]
        with pytest.raises(ValidationError):
            AllocationSpec.model_validate_json(json.dumps(candidate))
        assert list(validator.iter_errors(candidate)), case["name"]

    source = {"eval.id": "eval_01"}
    candidate = json.loads(json.dumps(baseline))
    candidate["runMetadataLabels"] = source
    candidate["leaseExpiresAt"] = datetime.fromisoformat(
        candidate["leaseExpiresAt"].replace("Z", "+00:00")
    )
    candidate["workerSessionMode"] = WorkerSessionMode.ISOLATED
    allocation = AllocationSpec.model_validate(candidate)
    source["eval.id"] = "changed"
    assert allocation.run_metadata_labels == {"eval.id": "eval_01"}


def test_shared_worker_session_mode_cases_match_model_and_schema() -> None:
    cases = json.loads((FIXTURES / "worker-session-mode-cases.json").read_text())
    baseline = json.loads((FIXTURES / "valid" / "allocation-spec.json").read_text())
    schema_root = Path(__file__).parents[2] / "api" / "v1alpha1"
    schemas = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in schema_root.glob("*.schema.json")
    }
    registry = Registry().with_resources(
        [(schema["$id"], Resource.from_contents(schema)) for schema in schemas.values()]
    )
    validator = Draft202012Validator(schemas["allocation.schema.json"], registry=registry)

    for case in cases["valid"]:
        candidate = json.loads(json.dumps(baseline))
        candidate["workerSessionMode"] = case["value"]
        allocation = AllocationSpec.model_validate_json(json.dumps(candidate))
        assert allocation.worker_session_mode.value == case["value"]
        assert not list(validator.iter_errors(candidate)), case["name"]

    for case in cases["invalid"]:
        candidate = json.loads(json.dumps(baseline))
        if case.get("omit"):
            candidate.pop("workerSessionMode")
        else:
            candidate["workerSessionMode"] = case["value"]
        with pytest.raises(ValidationError):
            AllocationSpec.model_validate_json(json.dumps(candidate))
        assert list(validator.iter_errors(candidate)), case["name"]


WIRE_REF_ID_FIELDS = (
    ("agentTemplateRef", "templateId"),
    ("workerRuntimeRef", "runtimeId"),
    ("modelPolicyRef", "policyId"),
    ("toolsetRef", "toolsetId"),
    ("sandboxProfileRef", "sandboxProfileId"),
)


def _schema_pattern_accepts(schema: dict[str, Any], value: str) -> bool:
    # JSON Schema patterns use ECMA-262 semantics, where an anchored "$" never
    # matches before a trailing newline; jsonschema's re.search would accept one.
    return (
        len(value) <= schema.get("maxLength", len(value))
        and re.fullmatch(schema["pattern"], value) is not None
    )


def test_shared_config_identity_cases_match_runtime_and_schemas() -> None:
    cases = json.loads((FIXTURES / "config-identity-cases.json").read_text(encoding="utf-8"))
    schema_root = Path(__file__).parents[2] / "api" / "v1alpha1"
    schemas = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in schema_root.glob("*.schema.json")
    }
    common = schemas["common.schema.json"]["$defs"]
    gateway_ref = schemas["llm-gateway-config.schema.json"]["$defs"]["ref"]["properties"]
    wire_ids = [common[name]["properties"][field] for name, field in WIRE_REF_ID_FIELDS]
    wire_ids.append(gateway_ref["gatewayId"])
    wire_versions = [common[name]["properties"]["version"] for name, _ in WIRE_REF_ID_FIELDS]
    wire_versions.append(gateway_ref["version"])
    manifests = [
        schemas[name]["properties"]["metadata"]["properties"]
        for name in ("llm-gateway-config-manifest.schema.json",)
    ]

    def wire_accepts(identifier: str, version: str) -> bool:
        # Wire refs carry the grammar; every Runtime and schema layer must agree.
        try:
            ModelPolicyRef.model_validate(
                {"policyId": identifier, "version": version, "digest": "sha256:" + "0" * 64}
            )
            model = True
        except ValidationError:
            model = False
        results = {
            ID_PATTERN.fullmatch(identifier) is not None
            and VERSION_PATTERN.fullmatch(version) is not None,
            _schema_pattern_accepts(common["selector"], f"{identifier}@{version}"),
            all(_schema_pattern_accepts(item, identifier) for item in wire_ids)
            and all(_schema_pattern_accepts(item, version) for item in wire_versions),
            model,
        }
        assert len(results) == 1, (identifier, version)
        return results.pop()

    def manifest_accepts(identifier: str, version: str) -> bool:
        # Configuration documents also carry the configuration bounds.
        results = {
            _schema_pattern_accepts(metadata["name"], identifier)
            and _schema_pattern_accepts(metadata["version"], version)
            for metadata in manifests
        }
        assert len(results) == 1, (identifier, version)
        return results.pop()

    for kind, valid in (("valid", True), ("invalid", False)):
        for value in cases["id"][kind]:
            assert wire_accepts(value, "1") is valid, value
            assert manifest_accepts(value, "1") is valid, value
        for value in cases["version"][kind]:
            assert wire_accepts("a", value) is valid, value
            assert manifest_accepts("a", value) is valid, value
    longest_id = "a" * cases["id"]["maxLength"]
    longest_version = "1" * cases["version"]["maxLength"]
    assert wire_accepts(longest_id, "1") and manifest_accepts(longest_id, "1")
    assert wire_accepts("a", longest_version) and manifest_accepts("a", longest_version)
    # The Server bounds configuration identities before it resolves wire refs.
    assert wire_accepts(longest_id + "a", "1") and not manifest_accepts(longest_id + "a", "1")
    assert wire_accepts("a", longest_version + "1")
    assert not manifest_accepts("a", longest_version + "1")


def test_shared_golden_runtime_capability_cases_match_models_and_schemas() -> None:
    # Registration and heartbeat values the Server shows in Operations: the
    # Runtime models and the private schemas accept or reject each case alike.
    cases = json.loads((FIXTURES / "runtime-capability-cases.json").read_text(encoding="utf-8"))
    schema_root = Path(__file__).parents[2] / "api" / "v1alpha1"
    schemas = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in schema_root.glob("*.schema.json")
    }
    registry = Registry().with_resources(
        [(schema["$id"], Resource.from_contents(schema)) for schema in schemas.values()]
    )
    validators = {
        AgentRegistration: Draft202012Validator(
            schemas["agent-registration.schema.json"], registry=registry
        ),
        AgentHeartbeat: Draft202012Validator(
            schemas["agent-heartbeat.schema.json"], registry=registry
        ),
        AllocationSpec: Draft202012Validator(schemas["allocation.schema.json"], registry=registry),
    }
    fixtures = {
        AgentRegistration: "agent-registration.json",
        AgentHeartbeat: "agent-heartbeat.json",
        AllocationSpec: "allocation-spec.json",
    }

    def check(label: str, valid: bool, model: type[BaseModel], changes: dict[str, Any]) -> None:
        candidate = json.loads((FIXTURES / "valid" / fixtures[model]).read_text(encoding="utf-8"))
        candidate.update(changes)
        try:
            model.model_validate_json(json.dumps(candidate))
            accepted = True
        except ValidationError:
            accepted = False
        assert accepted is valid, f"{label}: model"
        assert (not list(validators[model].iter_errors(candidate))) is valid, f"{label}: schema"

    def tools(values: list[str]) -> dict[str, Any]:
        return {"supportedToolsets": [{"ref": "run-artifacts@1", "tools": values}]}

    def numbered(count: int, template: str) -> list[str]:
        return [template.format(index) for index in range(count)]

    tool_bound = cases["toolName"]["maxLength"]
    for valid, values in (
        (True, ["a" * tool_bound, *cases["toolName"]["valid"]]),
        (False, ["a" * (tool_bound + 1), *cases["toolName"]["invalid"]]),
    ):
        for tool in values:
            check(f"tool {tool!r}", valid, AgentRegistration, tools([tool]))
            # Logical Agent names use the same grammar: Operations shows them.
            check(f"logicalAgentName {tool!r}", valid, AllocationSpec, {"logicalAgentName": tool})
    most_tools = cases["toolsPerToolset"]["maxItems"]
    check("most tools", True, AgentRegistration, tools(numbered(most_tools, "tool_{:03d}")))
    check(
        "too many tools", False, AgentRegistration, tools(numbered(most_tools + 1, "tool_{:03d}"))
    )

    longest_ref = "a" * (cases["capabilityRefs"]["maxLength"] - 2) + "@1"
    most_refs = cases["capabilityRefs"]["maxItems"]
    for field in ("supportedRuntimes", "supportedSandboxProfiles", "supportedToolsets"):

        def refs(values: list[str], field: str = field) -> dict[str, Any]:
            if field == "supportedToolsets":
                return {field: [{"ref": ref, "tools": ["read_artifact"]} for ref in values]}
            return {field: values}

        check(f"{field} longest ref", True, AgentRegistration, refs([longest_ref]))
        check(f"{field} oversized ref", False, AgentRegistration, refs(["a" + longest_ref]))
        check(
            f"{field} most refs",
            True,
            AgentRegistration,
            refs(numbered(most_refs, "ref-{:03d}@1")),
        )
        check(
            f"{field} too many refs",
            False,
            AgentRegistration,
            refs(numbered(most_refs + 1, "ref-{:03d}@1")),
        )

    identity_bound = cases["identity"]["maxLength"]
    for valid, values in (
        (True, ["a" * identity_bound, *cases["identity"]["valid"]]),
        (False, ["a" * (identity_bound + 1), *cases["identity"]["invalid"]]),
    ):
        for identity in values:
            check(
                f"registration instanceId {identity!r}",
                valid,
                AgentRegistration,
                {"instanceId": identity},
            )
            check(
                f"registration allocationId {identity!r}",
                valid,
                AgentRegistration,
                {
                    "observedState": "allocated",
                    "allocations": [{"allocationId": identity, "observedState": "allocated"}],
                },
            )
            check(
                f"heartbeat instanceId {identity!r}",
                valid,
                AgentHeartbeat,
                {"instanceId": identity},
            )
            check(
                f"heartbeat allocationId {identity!r}",
                valid,
                AgentHeartbeat,
                {"allocations": [{"allocationId": identity, "observedState": "allocated"}]},
            )


def test_shared_run_metadata_labels_exist_only_on_allocation_telemetry_input() -> None:
    assert "run_metadata_labels" in AllocationSpec.model_fields
    for model in (
        StageContentRequest,
        WorkerCompletion,
        AgentStateSnapshot,
        RuntimeReport,
    ):
        assert "run_metadata_labels" not in model.model_fields


def test_shared_schema_files_are_json_objects() -> None:
    schema_root = Path(__file__).parents[2] / "api" / "v1alpha1"
    schemas: list[dict[str, Any]] = [
        json.loads(path.read_text(encoding="utf-8")) for path in schema_root.glob("*.schema.json")
    ]
    assert len(schemas) >= 5
    expected_draft = "https://json-schema.org/draft/2020-12/schema"
    assert all(schema.get("$schema") == expected_draft for schema in schemas)


def test_shared_schema_ids_are_unique_across_the_api_catalog() -> None:
    owners: dict[str, Path] = {}
    for path in (Path(__file__).parents[2] / "api").rglob("*.schema.json"):
        schema = json.loads(path.read_bytes())
        schema_id = schema["$id"]
        assert schema_id not in owners, (schema_id, owners.get(schema_id), path)
        owners[schema_id] = path


def test_shared_json_schemas_accept_and_reject_the_golden_fixtures() -> None:
    for kind, expected_valid in (("valid", True), ("invalid", False)):
        for path in (FIXTURES / kind).glob("*.json"):
            if path.stem not in FIXTURE_SCHEMAS:
                # These cases exercise semantic invariants or duplicate JSON keys
                # in the applicable codecs, which JSON Schema cannot express.
                assert "reason" in INDEX[kind][path.name]
                continue
            validator = private_validator(FIXTURE_SCHEMAS[path.stem])
            errors = list(validator.iter_errors(json.loads(path.read_text(encoding="utf-8"))))
            assert bool(errors) is not expected_valid, (path.name, errors)


@pytest.mark.parametrize(
    "case",
    json.loads((FIXTURES / "worker-result-size-cases.json").read_text()),
    ids=lambda case: case["name"],
)
def test_shared_worker_result_size_shared_golden_cases(case: dict[str, Any]) -> None:
    value = json.loads((FIXTURES / "valid/worker-completion-empty-observations.json").read_text())
    value["result"]["result"] = case["prefix"] + case["unit"] * case["repeat"]
    if case["padding"]:
        value["result"]["artifacts"] = {
            "p" * case["padding"]: {"namespace": "review", "name": "report", "revision": "r1"}
        }
    if case["integer"] is not None:
        value["stateRevision"] = case["integer"]
        value["result"]["observations"]["tools"] = {
            "read_file": {"calls": case["integer"], "failures": 0}
        }
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert len(raw) == case["json_bytes"]
    if case["integer"] is not None:
        # The schema bounds each integer but cannot count the encoded envelope.
        schema_errors = list(private_validator("worker-completion.schema.json").iter_errors(value))
        assert bool(schema_errors) is not case["valid"], schema_errors
    if case["valid"]:
        parsed = decode_private(WorkerCompletion, raw)
        assert len(parsed.model_dump_json(by_alias=True, exclude_none=True).encode()) == len(raw)
    else:
        with pytest.raises(PrivateProtocolDecodeError):
            decode_private(WorkerCompletion, raw)


def _member_pointers(value: Any, prefix: str = "") -> list[str]:
    """Return the JSON Pointer of every object member in value."""
    pointers: list[str] = []
    if isinstance(value, dict):
        for key in sorted(value):
            pointer = prefix + "/" + key.replace("~", "~0").replace("/", "~1")
            pointers.append(pointer)
            pointers.extend(_member_pointers(value[key], pointer))
    elif isinstance(value, list):
        for position, item in enumerate(value):
            pointers.extend(_member_pointers(item, f"{prefix}/{position}"))
    return pointers


def _mutated(raw: str, pointer: str, *, null: bool) -> Any:
    """Return raw decoded with the member at pointer removed or set to null."""
    document = json.loads(raw)
    parts = [part.replace("~1", "/").replace("~0", "~") for part in pointer.split("/")[1:]]
    target = document
    for part in parts[:-1]:
        target = target[int(part)] if isinstance(target, list) else target[part]
    if null:
        target[parts[-1]] = None
    else:
        del target[parts[-1]]
    return document


def test_shared_required_member_cases_are_rejected() -> None:
    """Every omitted member or null member/map value the schema rejects is rejected privately.

    api/testdata/v1alpha1/required-member-cases.json is generated by the Go
    test of the same purpose; recomputing it here holds both schema validators
    to the same cases.
    """
    committed = json.loads((FIXTURES / "required-member-cases.json").read_text(encoding="utf-8"))
    computed: dict[str, dict[str, list[str]]] = {}
    for name, entry in sorted(INDEX["valid"].items()):
        raw = (FIXTURES / "valid" / name).read_text(encoding="utf-8")
        validator = private_validator(entry["schema"])

        def rejects(document: Any, validator: Any = validator) -> bool:
            return any(True for _ in validator.iter_errors(document))

        pointers = _member_pointers(json.loads(raw))
        omit = sorted(p for p in pointers if rejects(_mutated(raw, p, null=False)))
        computed[name] = {
            "omit": omit,
            "null": sorted(p for p in pointers if rejects(_mutated(raw, p, null=True))),
        }
    assert computed == committed["cases"]

    accepted: list[str] = []
    tested = 0
    for name, cases in computed.items():
        model_name = INDEX["valid"][name]["type"]
        if model_name in GO_ONLY_TYPES:
            continue
        model = MODELS[model_name]
        raw = (FIXTURES / "valid" / name).read_text(encoding="utf-8")
        decode_private(model, raw)
        for kind, null in (("omit", False), ("null", True)):
            for pointer in cases[kind]:
                tested += 1
                try:
                    decode_private(model, json.dumps(_mutated(raw, pointer, null=null)))
                except PrivateProtocolDecodeError:
                    continue
                accepted.append(f"{name} {kind} {pointer}")
    assert tested > 0
    assert accepted == []


def test_shared_runtime_endpoint_boundaries():
    from contractor_runtime.contracts.base import _require_runtime_endpoint

    cases = json.loads((FIXTURES / "runtime-endpoint-cases.json").read_text())["cases"]
    assert cases
    for case in cases:
        if case["valid"]:
            assert _require_runtime_endpoint("endpoint", case["url"]) == case["url"]
        else:
            with pytest.raises(ValueError):
                _require_runtime_endpoint("endpoint", case["url"])


def test_shared_private_rpc_origins():
    from contractor_runtime.contracts.base import parse_private_rpc_origin

    cases = json.loads((FIXTURES / "private-rpc-origin-cases.json").read_bytes())
    for value in cases["valid"]:
        assert parse_private_rpc_origin("endpoint", value).scheme == "https"
    for value in cases["invalid"]:
        with pytest.raises(ValueError):
            parse_private_rpc_origin("endpoint", value)


def test_shared_compactor_call_policy():
    from contractor_runtime.contracts.planner import PlannerCompaction
    from contractor_runtime.contracts.settings import (
        ResolvedModelPolicy,
        _require_worker_compactor_policy,
    )
    from contractor_runtime.worker.compaction import MAX_COMPACTION_SUMMARY_BYTES

    fixture = json.loads((FIXTURES.parent / "compactor-policy-cases.json").read_text())
    assert fixture["summaryLimits"]["worker"] == MAX_COMPACTION_SUMMARY_BYTES
    for case in fixture["cases"]:
        raw = {
            "ref": {"policyId": "compactor", "version": "1", "digest": "sha256:" + "a" * 64},
            "model": "test-model",
            "contextWindowTokens": 131072,
            "maxOutputTokens": 2048,
            "maxTotalTokens": 140000,
            "maxModelCalls": case["calls"],
        }

        def worker(raw=raw):
            _require_worker_compactor_policy(ResolvedModelPolicy.model_validate(raw))

        def planner(raw=raw):
            PlannerCompaction.model_validate(
                {
                    "instructions": "Compact.",
                    "threshold": 100,
                    "keepRecentGroups": 1,
                    "maxCompactions": 8,
                    "policy": raw,
                }
            )

        for valid, validate in [(case["workerValid"], worker), (case["plannerValid"], planner)]:
            if valid:
                validate()
            else:
                with pytest.raises(ValueError):
                    validate()


def test_shared_material_wire_rejects_conflicting_roles_and_invalid_targets():
    def fixture():
        return json.loads((FIXTURES / "valid" / "allocation-spec-openapi.json").read_text())

    AllocationSpec.model_validate_json(json.dumps(fixture()))
    for target in (
        "",
        "../escape",
        ".materials/report.md",
        ".materials",
        ".materials/report.md/child",
    ):
        data = fixture()
        data["workspace"]["files"][1]["target"] = target
        with pytest.raises(ValueError, match=r"target|path"):
            AllocationSpec.model_validate_json(json.dumps(data))
    for namespace, name in [
        ("inputs", "existing_openapi"),
        ("builder", "openapi"),
        ("skills", "secret"),
    ]:
        data = fixture()
        data["workspace"]["files"][0]["artifact"].update(namespace=namespace, name=name)
        with pytest.raises(ValueError, match="distinct permitted bindings"):
            AllocationSpec.model_validate_json(json.dumps(data))
    data = fixture()
    del data["workspace"]["files"][0]["artifact"]["revision"]
    with pytest.raises(ValueError, match="revision is required"):
        AllocationSpec.model_validate_json(json.dumps(data))
    data = fixture()
    data["workspace"]["files"] = [{"target": str(i)} for i in range(33)]
    with pytest.raises(ValueError, match="at most 32"):
        AllocationSpec.model_validate_json(json.dumps(data))
    for toolset, tool in [
        ("openapi", "read_openapi_document"),
        ("run-artifacts", "read_artifact"),
        ("edit-files", "write_file"),
    ]:
        data = fixture()
        selections = data["agentTemplate"]["toolsets"]
        if toolset == "openapi":
            selections[0]["tools"].append(tool)
        else:
            selections.append({"ref": {"toolsetId": toolset, "version": "1"}, "tools": [tool]})
        with pytest.raises(ValueError, match="incompatible material tool selection"):
            AllocationSpec.model_validate_json(json.dumps(data))


def test_shared_likec4_workspace_bindings():
    def fixture():
        return json.loads((FIXTURES / "valid" / "allocation-spec-likec4.json").read_text())

    AllocationSpec.model_validate_json(json.dumps(fixture()))
    collision = fixture()
    collision["agentTemplate"]["toolsets"][1]["tools"].append("finish_likec4_pass")
    collision["workspace"]["files"][0]["output"] = "progress"
    with pytest.raises(ValueError, match="distinct permitted bindings"):
        AllocationSpec.model_validate_json(json.dumps(collision))
    for group, patch in [
        ("files", {"output": ""}),
        ("files", {"output": "architecture"}),
        ("files", {"artifact": None}),
        ("sets", {"output": "notes"}),
        ("sets", {"artifact": {"namespace": "other", "name": "notes", "revision": "rev"}}),
        ("sets", {"target": "notes.md/nested"}),
    ]:
        data = fixture()
        data["workspace"][group][0].update(patch)
        with pytest.raises(ValueError):
            AllocationSpec.model_validate_json(json.dumps(data))
    for index, tools in [
        (1, ["read_likec4"]),
        (1, ["append_likec4", "write_likec4"]),
        (0, ["read_file"]),
    ]:
        data = fixture()
        data["agentTemplate"]["toolsets"][index]["tools"] = tools
        with pytest.raises(ValueError):
            AllocationSpec.model_validate_json(json.dumps(data))
    data = fixture()
    data["workspace"] = {"mode": "overlay", "files": [], "sources": []}
    data["agentTemplate"]["toolsets"][0]["tools"] = ["read_file"]
    with pytest.raises(ValueError):
        AllocationSpec.model_validate_json(json.dumps(data))


def test_shared_document_scope():
    for case in json.loads((FIXTURES / "document-scope-cases.json").read_bytes()):
        data = json.loads((FIXTURES / "valid" / "allocation-spec-likec4.json").read_bytes())
        doc = data["preparedDocument"]
        doc["scope"] = case["scope"]
        doc["progress"] = {"namespace": "previous", "name": "progress", "revision": "p1"}
        if not case.get("missingSeed"):
            doc["seed"] = {"namespace": "previous", "name": "architecture", "revision": "d1"}
        if case.get("inputProgress"):
            doc["progress"]["namespace"] = "inputs"
        if case.get("missingRevision"):
            del doc["progress"]["revision"]
        if not case.get("missingSource"):
            data["workspace"]["sources"] = [
                {
                    "target": "",
                    "artifact": {"namespace": "inputs", "name": "source", "revision": "s1"},
                }
            ]
        if not case.get("missingFinish"):
            data["agentTemplate"]["toolsets"][1]["tools"] = [
                "append_likec4",
                "read_likec4",
                "finish_likec4_pass",
            ]
        if case["valid"]:
            AllocationSpec.model_validate_json(json.dumps(data))
        else:
            with pytest.raises(ValueError):
                AllocationSpec.model_validate_json(json.dumps(data))


_PRIVATE_DATES = json.loads((FIXTURES / "private-timestamps.json").read_bytes())


@pytest.mark.parametrize(
    ("filename", "fields"),
    [
        ("agent-registration.json", ["startedAt"]),
        ("finalize-allocation.json", ["deadline"]),
        ("abort-allocation.json", ["deadline"]),
        ("allocation-spec.json", ["leaseExpiresAt"]),
        ("stage-content-request.json", ["deadline"]),
        ("allocation-final-response.json", ["report.startedAt", "report.finishedAt"]),
        ("allocation-spec-engagement-metadata.json", ["engagement.authorizedAt"]),
    ],
)
@pytest.mark.parametrize(
    ("valid", "stamp"),
    [(kind == "valid", stamp) for kind, values in _PRIVATE_DATES.items() for stamp in values],
)
def test_shared_private_timestamps(filename, fields, valid, stamp):
    model = VALID_MODELS[filename]
    value = json.loads((FIXTURES / "valid" / filename).read_bytes())
    for path in fields:
        obj = value
        *parents, key = path.split(".")
        for parent in parents:
            obj = obj[parent]
        assert key in obj
        obj[key] = stamp
    raw = json.dumps(value)
    if valid:
        assert decode_private(model, raw)
    else:
        with pytest.raises(PrivateProtocolDecodeError):
            decode_private(model, raw)


def test_shared_private_deadline_accepts_only_aware_nonzero_datetimes():
    value = json.loads((FIXTURES / "valid" / "finalize-allocation.json").read_bytes())
    value["deadline"] = datetime.fromisoformat("2026-04-03T11:03:00+02:00")
    assert FinalizeAllocationRequest.model_validate(value).deadline == value["deadline"]
    for invalid in (datetime(2026, 4, 3), datetime.min.replace(tzinfo=UTC), 1893456000):
        value["deadline"] = invalid
        with pytest.raises(ValueError):
            FinalizeAllocationRequest.model_validate(value)


def test_shared_private_timestamp_schema_matches_wire_grammar():
    from contractor_runtime.contracts.base import _WIRE_TIMESTAMP

    schema = private_schemas()["common.schema.json"]["$defs"]["privateTimestamp"]
    assert schema["pattern"] == _WIRE_TIMESTAMP.pattern
    validator = private_validator("common.schema.json#/$defs/privateTimestamp")
    for value in _PRIVATE_DATES["valid"]:
        validator.validate(value)
    for value in _PRIVATE_DATES["invalid"]:
        # Calendar dates and zero instants are domain checks.
        if value.startswith(("0001-", "2026-02-29")):
            continue
        assert not validator.is_valid(value)
