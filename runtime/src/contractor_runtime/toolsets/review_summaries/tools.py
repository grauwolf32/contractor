"""One lazy snapshot shared by the review summary tools in an allocation."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import Field, model_validator

from contractor_runtime.artifacts import ArtifactClient, ArtifactClientError
from contractor_runtime.contracts.base import MAX_EXACT_INTEGER, WireModel, WireTimestamp
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.tool_errors import ToolResultDiagnostic
from contractor_runtime.core.tool_metrics import RecordedToolCall
from contractor_runtime.toolsets.common.artifacts import ArtifactClientFactory, _unconfigured_client
from contractor_runtime.toolsets.common.factory import require_selected_tools
from contractor_runtime.toolsets.common.resources import ToolResources

Count = Annotated[int, Field(ge=0, le=MAX_EXACT_INTEGER)]


class Hypotheses(WireModel):
    total: Count
    revisions: Count
    checks_with_hypotheses: Count
    in_finished_checks: Count

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if not (self.checks_with_hypotheses <= self.total <= self.revisions) or (
            self.in_finished_checks > self.total
            or bool(self.checks_with_hypotheses) != bool(self.total)
        ):
            raise ValueError("inconsistent hypothesis counts")
        return self


class Counts(WireModel):
    total: Count
    needs_review: Count
    unassessed_info: Count
    needs_evidence: Count
    confirmed: Count
    rejected: Count
    duplicate: Count
    analyst_rated: Count

    @model_validator(mode="after")
    def consistent(self) -> Self:
        states = self.model_dump(exclude={"total", "analyst_rated"})
        if sum(states.values()) != self.total or self.analyst_rated > self.total:
            raise ValueError("inconsistent review counts")
        return self


class Severity(WireModel):
    critical: Count
    high: Count
    medium: Count
    low: Count
    informational: Count
    unknown: Count


class Snapshot(WireModel):
    as_of: WireTimestamp
    scope: Literal["project", "allProjects"]
    hypotheses: Hypotheses | None = None
    facts: Counts | None = None
    findings: Counts | None = None
    severity: Severity | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.findings is None) != (self.severity is None):
            raise ValueError("missing severity breakdown")
        if self.facts and self.facts.needs_review:
            raise ValueError("informational observations are outside needs review")
        if self.findings and self.severity:
            if sum(self.severity.model_dump().values()) != self.findings.total:
                raise ValueError("inconsistent severity counts")
            if self.facts and (
                self.facts.total != self.severity.informational
                or self.facts.unassessed_info != self.findings.unassessed_info
                or any(n > getattr(self.findings, k) for k, n in self.facts.model_dump().items())
            ):
                raise ValueError("facts must be a subset of findings")
        return self


class SummaryUnavailable(Exception, ToolResultDiagnostic):
    code = "review_summary_unavailable"
    retryable = False
    diagnostic_message = "Summary unavailable for this turn. Counts are unknown."
    model_details: ClassVar[dict] = {}


_SECTIONS = {
    "get_hypotheses_summary": (
        "hypotheses",
        "Count current hypotheses, revisions including originals, checks with hypotheses "
        "and hypotheses in terminal checks. No individual records. Excludes evaluations.",
    ),
    "get_facts_summary": (
        "facts",
        "Count facts by review state. Facts are the informational subset of findings, "
        "not verified truth. Analyst-rated overlaps the states. Excludes evaluations.",
    ),
    "get_findings_summary": (
        "findings",
        "Count canonical findings including facts, by review state and effective severity "
        "(analyst rating when present, otherwise suggested). Analyst-rated overlaps the "
        "states. Excludes evaluations.",
    ),
}


class _Session:
    def __init__(self, client: ArtifactClient, fields: set[str]) -> None:
        self.client = client
        self.fields = fields
        self.lock = asyncio.Lock()
        self.snapshot: Snapshot | None = None
        self.attempted = False

    async def close(self) -> None:
        async with self.lock:
            self.attempted = True
            self.snapshot = None

    async def read(self, section: str) -> dict:
        async with self.lock:
            if not self.attempted:
                self.attempted = True
                try:
                    raw = await self.client.transport.read_review_summary(self.client.allocation_id)
                    snapshot = Snapshot.model_validate(raw, by_name=False, by_alias=True)
                except (ArtifactClientError, TimeoutError, ValueError):
                    raise SummaryUnavailable from None
                if snapshot.model_fields_set != self.fields:
                    raise SummaryUnavailable
                self.snapshot = snapshot
            if self.snapshot is None:
                raise SummaryUnavailable
            fields = {"as_of", "scope", section}
            if section == "findings":
                fields.add("severity")
            return self.snapshot.model_dump(mode="json", by_alias=True, include=fields)


_LABELS = {
    "total": "Total",
    "revisions": "Revisions",
    "checksWithHypotheses": "Checks with hypotheses",
    "inFinishedChecks": "In finished checks",
    "needsReview": "Needs review",
    "unassessedInfo": "Unassessed info",
    "needsEvidence": "Needs evidence",
    "confirmed": "Confirmed",
    "rejected": "Rejected",
    "duplicate": "Duplicate",
    "analystRated": "Analyst rated",
}


def _summary_view(section: str, data: dict) -> dict:
    note = {
        "facts": "Informational subset already included in findings.",
        "findings": "Includes facts. Severity uses the analyst rating when available.",
        "hypotheses": "Revisions include originals. Finished includes cancellations and failures.",
    }
    return {
        "scope": data["scope"],
        "asOf": data["asOf"],
        "note": note[section],
        "metrics": [{"label": _LABELS[k], "value": str(v)} for k, v in data[section].items()],
        "columns": ["Severity", "Count"] if "severity" in data else [],
        "rows": [{"cells": [k.capitalize(), str(v)]} for k, v in data.get("severity", {}).items()],
        "more": False,
    }


class _SummaryTool:
    def __init__(self, name: str, session: _Session, resources: ToolResources) -> None:
        self.name = self.__name__ = name
        self.section, self.__doc__ = _SECTIONS[name]
        self.session = session
        self.resources = resources

    async def __call__(self) -> dict:
        with (
            RecordedToolCall(self.resources.metrics, self.name, {}) as call,
            self.resources.assistant_trace.capture(self.name) as entry,
        ):
            result = await self.session.read(self.section)
            if self.resources.assistant_trace.enabled:
                entry["view"] = _summary_view(self.section, result)
            call.succeed({})
            return result

    async def close(self) -> None:
        await self.session.close()


class ReviewSummaryFactory:
    ref = "review-summaries@1"
    exported_tools = frozenset(_SECTIONS)
    infrastructure_channels = MappingProxyType({})

    def __init__(self, client_factory: ArtifactClientFactory | None = None) -> None:
        self._clients = client_factory or _unconfigured_client

    async def probe(self) -> frozenset[str]:
        return self.exported_tools

    async def create_selected(
        self,
        *,
        selected: Sequence[str],
        allocation_id: str,
        runtime_settings: RuntimeSettings,
        resources: ToolResources,
        **_: Any,
    ) -> Mapping[str, _SummaryTool]:
        require_selected_tools(selected, self.exported_tools)
        fields = {"as_of", "scope", *(_SECTIONS[name][0] for name in selected)}
        if "findings" in fields:
            fields.add("severity")
        session = _Session(self._clients(allocation_id, runtime_settings), fields)
        return {name: _SummaryTool(name, session, resources) for name in selected}
