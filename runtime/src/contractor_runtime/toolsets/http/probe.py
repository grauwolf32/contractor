"""Model-free bounded HTTP matrices with durable evidence and deduplication."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal

import jcs
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from contractor_runtime.artifacts import ArtifactAPIError
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.strict_json import strict_json_loads
from contractor_runtime.toolsets.common.artifact_write import (
    definite_write_rejection,
    write_artifact_exact,
)
from contractor_runtime.toolsets.common.artifacts import ArtifactClientFactory
from contractor_runtime.toolsets.common.factory import require_selected_tools
from contractor_runtime.toolsets.common.http_publication import HTTPExchangePublisher
from contractor_runtime.toolsets.common.resources import ToolResources
from contractor_runtime.toolsets.http.controlled import ControlledHTTPSession
from contractor_runtime.toolsets.http.errors import HTTPToolError
from contractor_runtime.workspace import AllocationWorkspace

PLAN_MEDIA_TYPE = "application/json"
PLAN_SCHEMA = "contractor.http-probe-plan.v1"
LEDGER_SCHEMA = "contractor.http-probe-ledger.v1"
MAX_PLAN_BYTES = 64 * 1024
MAX_LEDGER_BYTES = 128 * 1024
MAX_REQUESTS = 4
MAX_LEDGER_ENTRIES = 128
MAX_EVIDENCE_BYTES = 8 * 1024 * 1024


class _ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ProbeAuthorization(_ClosedModel):
    mode: Literal["anonymous", "actor", "cross_owner", "admin_control"]
    credential_id: str | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def exact_credential(self):
        if (self.mode == "anonymous") != (self.credential_id is None):
            raise ValueError("anonymous omits credential_id; every actor mode requires it")
        return self


class ProbeRequest(_ClosedModel):
    key: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._:-]+$")
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"] = "GET"
    url: str = Field(min_length=1, max_length=8192)
    headers: dict[str, str] = Field(default_factory=dict)
    query: dict[str, Any] = Field(default_factory=dict)
    body_type: Literal["none", "json", "form", "text"] = "none"
    body: Any = None
    follow_redirects: bool = False
    timeout: int | float | None = Field(default=None, ge=1, le=120)
    auth: ProbeAuthorization

    def fingerprint(self) -> str:
        import hashlib

        value = self.model_dump(exclude={"key", "auth"}, exclude_none=True)
        value["credential_id"] = self.auth.credential_id
        return hashlib.sha256(jcs.canonicalize(value)).hexdigest()


class ProbePlan(_ClosedModel):
    schema_: Literal[PLAN_SCHEMA] = Field(alias="schema")
    requests: list[ProbeRequest] = Field(min_length=1, max_length=MAX_REQUESTS)

    @model_validator(mode="after")
    def distinct_keys(self):
        if len({item.key for item in self.requests}) != len(self.requests):
            raise ValueError("Probe request keys must be unique")
        return self


class ProbeToolsetFactory:
    ref = "http-probes@1"
    exported_tools = frozenset({"execute_probe_plan"})
    infrastructure_channels = MappingProxyType(
        {"execute_probe_plan": frozenset({"runtime-http-client"})}
    )

    def __init__(self, client_factory: ArtifactClientFactory | None = None) -> None:
        self._client_factory = client_factory

    async def probe(self) -> frozenset[str]:
        return self.exported_tools if self._client_factory is not None else frozenset()

    async def create_selected(
        self,
        *,
        selected: Sequence[str],
        allocation_id: str,
        run_id: str,
        namespace: str,
        runtime_settings: RuntimeSettings,
        workspace: AllocationWorkspace,
        resources: ToolResources,
        controlled_http: Any = None,
        **_: Any,
    ) -> Mapping[str, Any]:
        del workspace
        require_selected_tools(selected, self.exported_tools)
        if controlled_http is None or self._client_factory is None:
            raise RuntimeError("http-probes@1 requires controlled Audit HTTP and Artifact client")
        session = ControlledHTTPSession(
            controlled_http,
            runtime_settings.request_timeout_seconds,
            captures=resources.http_captures,
        )
        client = self._client_factory(allocation_id, runtime_settings)
        tool = HTTPProbeTool(
            session,
            client,
            run_id,
            runtime_settings.request_timeout_seconds,
            resources.http_captures,
        )
        return {name: tool for name in selected}


class HTTPProbeTool:
    name = "execute_probe_plan"
    description = """Execute one bounded declarative HTTP Probe without a model.

    Args:
        plan_ref: Exact application/json Artifact containing a Probe plan.
        ledger_ref: Optional exact prior Probe ledger or primary Probe report Artifact.
            A primary report carries the same cumulative ledger, so ordinary
            task-results can route it directly into the next Probe.

    Returns:
        Ordered response observations, a terminal outcome and selected exchange
        references. HTTP status is data; non-anonymous 401 stops the plan.
    """

    def __init__(self, session, client, run_id: str, timeout: int, captures) -> None:
        self._session = session
        self._client = client
        self._publisher = HTTPExchangePublisher(client, captures, run_id, timeout)
        self._invocation_id = "probe-" + uuid.uuid4().hex
        self._exchange_data: list[tuple[int, bytes]] = []
        self._ledger = _empty_ledger()
        self.__name__ = self.name
        self.__doc__ = self.description

    async def close(self) -> None:
        await self._session.close()

    async def __call__(
        self,
        plan_ref: dict[str, Any],
        ledger_ref: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        plan = await self._read_plan(plan_ref)
        self._ledger = await self._read_ledger(ledger_ref)
        results: list[dict[str, Any]] = []
        outcome = self._preflight(plan)
        if outcome is not None:
            return self._observation(outcome, results)

        outcome = "completed"
        for request in plan.requests:
            result = await self._execute(request)
            results.append(result)
            self._ledger["requests"].append(_ledger_entry(request, result))
            if result.get("outcome") == "credential_rejected":
                outcome = "credential_rejected"
                break
            if result.get("outcome") == "request_failed":
                outcome = "request_failed"
                break
        return self._observation(outcome, results)

    async def _read_plan(self, value: dict[str, Any]) -> ProbePlan:
        try:
            ref = ArtifactRef.model_validate(value).require_exact()
            artifact = await self._client.read_artifact(ref, max_bytes=MAX_PLAN_BYTES)
            if artifact.media_type != PLAN_MEDIA_TYPE:
                raise ValueError("Probe plan media type")
            return ProbePlan.model_validate(strict_json_loads(artifact.data))
        except ArtifactAPIError:
            raise
        except (ValueError, TypeError, ValidationError, UnicodeError):
            raise ToolInputError("Invalid Probe plan or plan Artifact") from None

    async def _read_ledger(self, value: dict[str, Any] | None) -> dict[str, Any]:
        if value is None:
            return _empty_ledger()
        try:
            ref = ArtifactRef.model_validate(value).require_exact()
            artifact = await self._client.read_artifact(ref, max_bytes=MAX_LEDGER_BYTES)
            if artifact.media_type != PLAN_MEDIA_TYPE:
                raise ValueError("Probe ledger media type")
            document = strict_json_loads(artifact.data)
            if isinstance(document, dict) and document.get("tool") == "execute_probe_plan":
                observation = document.get("observation")
                if not isinstance(observation, dict) or observation.get("status") != "completed":
                    raise ValueError("Probe report outcome")
                document = observation.get("ledger")
            _validate_ledger(document)
            return document
        except ArtifactAPIError:
            raise
        except (ValueError, TypeError, ValidationError, UnicodeError):
            raise ToolInputError("Invalid Probe ledger Artifact") from None

    def _preflight(self, plan: ProbePlan) -> str | None:
        prior = {item["fingerprint"] for item in self._ledger["requests"]}
        planned = [item.fingerprint() for item in plan.requests]
        if len(set(planned)) != len(planned) or prior.intersection(planned):
            return "duplicate_rejected"
        if len(prior) + len(planned) > MAX_LEDGER_ENTRIES:
            return "ledger_exhausted"
        credentials = {
            item["credential_id"] for item in self._session.credential_catalog()
        }
        if any(
            item.auth.credential_id is not None
            and item.auth.credential_id not in credentials
            for item in plan.requests
        ):
            raise ToolInputError("Probe credential is unavailable")
        return None

    async def _execute(self, request: ProbeRequest) -> dict[str, Any]:
        base = {
            "key": request.key,
            "auth_mode": request.auth.mode,
            "credential_id": request.auth.credential_id,
            "fingerprint": request.fingerprint(),
        }
        try:
            response = await self._session.request(
                url=request.url,
                method=request.method,
                headers=request.headers,
                query=request.query,
                body_type=request.body_type,
                body=request.body,
                timeout_seconds=request.timeout,
                follow_redirects=request.follow_redirects,
                invocation_id=self._invocation_id,
                credential_id=request.auth.credential_id,
            )
        except HTTPToolError as error:
            return {**base, "outcome": "request_failed", "error": error.code}
        request_id = response["request_id"]
        selected = await self._publisher.prepare(
            self._invocation_id, [request_id], max_bytes=MAX_EVIDENCE_BYTES
        )
        self._exchange_data.extend(selected)
        outcome = (
            "credential_rejected"
            if request.auth.mode != "anonymous" and response.get("status") == 401
            else "response"
        )
        return {**base, **response, "outcome": outcome}

    def _observation(self, outcome: str, results: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "status": "completed",
            "outcome": outcome,
            "results": results,
            "evidence": [],
            "ledger": self._ledger,
            "ledgerCount": len(self._ledger["requests"]),
        }

    async def publish_outputs(
        self, observation: dict, outputs: dict[str, ArtifactRef], arguments: dict | None = None
    ) -> dict:
        del arguments
        if "ledger" not in outputs:
            raise ValueError("Probe requires a ledger output binding")
        evidence = []
        for request_id, data in self._exchange_data:
            selected = strict_json_loads(
                await self._publisher.publish(self._invocation_id, request_id, data)
            )
            evidence.append({"request_id": request_id, "ref": selected["ref"]})
        data = jcs.canonicalize(self._ledger)
        if len(data) > MAX_LEDGER_BYTES:
            raise ValueError("Probe ledger exceeds its byte limit")
        ledger = await write_artifact_exact(
            self._client,
            outputs["ledger"],
            data=data,
            media_type=PLAN_MEDIA_TYPE,
            expected_revision=None,
            max_bytes=MAX_LEDGER_BYTES,
            reject_first=lambda error: (
                definite_write_rejection(error) and error.code != "artifact_conflict"
            ),
            reject_replay=lambda error: (
                definite_write_rejection(error) and error.code != "artifact_conflict"
            ),
        )
        return {
            **observation,
            "evidence": evidence,
            "artifacts": {
                "ledger": ledger.artifact.require_exact().model_dump(by_alias=True)
            },
        }


def _empty_ledger() -> dict[str, Any]:
    return {"schema": LEDGER_SCHEMA, "requests": []}


def _validate_ledger(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {"schema", "requests"}:
        raise ValueError("Probe ledger shape")
    if value["schema"] != LEDGER_SCHEMA or not isinstance(value["requests"], list):
        raise ValueError("Probe ledger schema")
    if len(value["requests"]) > MAX_LEDGER_ENTRIES:
        raise ValueError("Probe ledger size")
    fingerprints = set()
    for item in value["requests"]:
        if not isinstance(item, dict) or not isinstance(item.get("fingerprint"), str):
            raise ValueError("Probe ledger entry")
        if len(item["fingerprint"]) != 64 or any(
            char not in "0123456789abcdef" for char in item["fingerprint"]
        ):
            raise ValueError("Probe ledger fingerprint")
        if item["fingerprint"] in fingerprints:
            raise ValueError("Probe ledger duplicate")
        fingerprints.add(item["fingerprint"])


def _ledger_entry(request: ProbeRequest, result: dict[str, Any]) -> dict[str, Any]:
    entry = {
        "fingerprint": request.fingerprint(),
        "method": request.method,
        "url": request.url,
        "auth_mode": request.auth.mode,
        "credential_id": request.auth.credential_id,
        "outcome": result["outcome"],
    }
    if "request_id" in result:
        entry["request_id"] = result["request_id"]
    if "status" in result:
        entry["status"] = result["status"]
    return entry
