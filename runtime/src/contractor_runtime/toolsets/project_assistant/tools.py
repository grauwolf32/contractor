"""Selected administrative views of the live allocation's own data."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contractor_runtime.artifacts import ArtifactClient, ArtifactClientError
from contractor_runtime.contracts.base import RESOURCE_ID_PATTERN, WireModel, WireTimestamp
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.core.tool_errors import ToolResultDiagnostic
from contractor_runtime.core.tool_metrics import RecordedToolCall
from contractor_runtime.toolsets.common.artifacts import ArtifactClientFactory, _unconfigured_client
from contractor_runtime.toolsets.common.factory import require_selected_tools
from contractor_runtime.toolsets.common.resources import ToolResources

Cell = Annotated[str, Field(max_length=240)]


class Metric(WireModel):
    label: Cell
    value: Cell


class Row(WireModel):
    cells: list[Cell] = Field(min_length=1, max_length=6)


class View(WireModel):
    scope: Literal["project", "allProjects"]
    as_of: WireTimestamp
    note: Cell
    more: bool
    metrics: list[Metric] = Field(max_length=12)
    columns: list[Cell] = Field(max_length=6)
    rows: list[Row] = Field(max_length=6)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if any(len(row.cells) != len(self.columns) for row in self.rows):
            raise ValueError("inconsistent table")
        return self


_FINDING_COLUMNS = ["ID", "Project ID", "Project", "Title", "Review", "Severity"]
_DIRECTORIES = {
    "list_review_findings": _FINDING_COLUMNS,
    "list_review_facts": _FINDING_COLUMNS,
    "list_review_hypotheses": ["ID", "Project ID", "Project", "Statement", "Check", "Revision"],
    "compare_review_projects": [
        "Project ID",
        "Project",
        "Hypotheses",
        "Findings",
        "Facts",
        "Duplicates",
    ],
}


def _valid_ids(tool: str, cells: list[str]) -> bool:
    indices = {"compare_review_projects": (0,), "list_review_hypotheses": (0, 1, 4)}.get(
        tool, (0, 1)
    )
    return all(re.fullmatch(RESOURCE_ID_PATTERN, cells[i]) for i in indices)


class DirectoryRow(WireModel):
    cells: list[Annotated[str, Field(max_length=256)]] = Field(min_length=6, max_length=6)


class DirectoryView(View):
    rows: list[DirectoryRow] = Field(max_length=128)


class Unavailable(Exception, ToolResultDiagnostic):
    code = "assistant_view_unavailable"
    retryable = False
    diagnostic_message = "Data unavailable in this scope. Do not infer missing values or retry."
    model_details: ClassVar[dict] = {}


class _Tool:
    def __init__(
        self, name: str, description: str, client: ArtifactClient, resources: ToolResources
    ) -> None:
        self.name = self.__name__ = name
        self.__doc__ = description
        self.client = client
        self.resources = resources

    async def close(self) -> None:
        self.resources.assistant_trace.reset()

    async def _read(self, **args: Any) -> dict:
        with (
            RecordedToolCall(self.resources.metrics, self.name, {}) as metrics,
            self.resources.assistant_trace.capture(self.name) as entry,
        ):
            for key, value in args.items():
                if key == "days":
                    if type(value) is not int or value not in (7, 30):
                        raise ToolInputError("Choose 7 or 30 UTC days.")
                    entry["days"] = value
                elif (
                    not isinstance(value, str)
                    or len(value) > 128
                    or (value and not value.isprintable())
                ):
                    raise ToolInputError("Filters must be at most 128 printable characters.")
            request = {"tool": self.name, **{k: v for k, v in args.items() if v != ""}}
            try:
                raw = await self.client.transport.read_assistant_view(
                    self.client.allocation_id, request
                )
                view = View.model_validate(raw, by_name=False, by_alias=True)
            except (ArtifactClientError, TimeoutError, ValueError):
                raise Unavailable from None
            result = view.model_dump(mode="json", by_alias=True)
            entry["view"] = deepcopy(result)
            metrics.succeed({"rows": len(view.rows), "metrics": len(view.metrics)})
            return result


class _Period(_Tool):
    async def __call__(self, days: int = 7) -> dict:
        return await self._read(days=days)


class _Projects(_Tool):
    async def __call__(self, query: str = "") -> dict:
        return await self._read(query=query)


class _Materials(_Tool):
    async def __call__(self, query: str = "", category: str = "", revision: str = "") -> dict:
        return await self._read(query=query, category=category, revision=revision)


class _Leaderboard(_Tool):
    async def __call__(self, experiment: str = "") -> dict:
        return await self._read(experiment=experiment)


class _Directory(_Tool):
    async def __call__(self, page: int = 1) -> dict:
        trace = self.resources.assistant_trace
        with (
            RecordedToolCall(self.resources.metrics, self.name, {}) as metrics,
            trace.capture(self.name) as entry,
        ):
            previous = [c["view"] for c in trace.calls if c["tool"] == self.name and "view" in c]
            if (
                type(page) is not int
                or page != len(previous) + 1
                or (previous and not previous[-1]["more"])
            ):
                raise ToolInputError("Read consecutive pages starting at 1. Stop at more=false.")
            request = {"tool": self.name, "page": page}
            if previous:
                request["revision"] = previous[0]["metrics"][-1]["value"]
            try:
                raw = await self.client.transport.read_assistant_view(
                    self.client.allocation_id, request
                )
                view = DirectoryView.model_validate(raw, by_name=False, by_alias=True)
                values = {m.label: m.value for m in view.metrics}
                if (
                    [m.label for m in view.metrics] != ["Page", "Records", "Shortened", "Snapshot"]
                    or values["Page"] != str(page)
                    or values["Records"] != str(len(view.rows))
                    or not values["Snapshot"]
                    or not values["Shortened"].isdecimal()
                    or int(values["Shortened"]) > len(view.rows)
                    or (view.more and len(view.rows) != 128)
                    or (
                        previous
                        and (
                            values["Snapshot"] != request["revision"]
                            or view.scope != previous[0]["scope"]
                        )
                    )
                    or view.columns != _DIRECTORIES[self.name]
                    or any(not _valid_ids(self.name, row.cells) for row in view.rows)
                ):
                    raise ValueError("invalid register page")
            except (ArtifactClientError, TimeoutError, ValueError):
                raise Unavailable from None
            # Reserve one slot per page even if the model sent parallel requests.
            if len(previous) != sum(c["tool"] == self.name and "view" in c for c in trace.calls):
                raise ToolInputError("This page was already loaded.")
            entry["view"] = view.model_dump(mode="json", by_alias=True)
            metrics.succeed({"rows": len(view.rows)})
            # The model names rows by short numbers. Routing IDs stay in the card.
            totals = self.name == "compare_review_projects"
            start = (page - 1) * 128
            return {
                "scope": view.scope,
                "asOf": entry["view"]["asOf"],
                "page": page,
                "more": view.more,
                "shortened": int(values["Shortened"]),
                "note": view.note,
                "columns": ["number", *view.columns[1 if totals else 2 :]],
                "rows": [
                    [start + i, *row.cells[1 if totals else 2 :]]
                    for i, row in enumerate(view.rows, 1)
                ],
            }


class DuplicateGroup(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    original: int
    duplicates: list[int]
    reason: str


class _Suggestions(_Tool):
    async def __call__(self, groups: list[DuplicateGroup]) -> dict:
        trace = self.resources.assistant_trace
        with (
            RecordedToolCall(self.resources.metrics, self.name, {}) as metrics,
            trace.capture(self.name) as entry,
        ):
            pages = [
                c["view"]
                for c in trace.calls
                if c["tool"] == "list_review_findings" and "view" in c
            ]
            if not pages:
                raise ToolInputError("First read list_review_findings on this turn.")
            records = [row["cells"] for v in pages for row in v["rows"]]
            used = {
                (row["cells"][3], row["cells"][4])
                for c in trace.calls
                if c["tool"] == self.name and "view" in c
                for row in c["view"]["rows"]
            }
            rows = []
            if not isinstance(groups, list) or len(groups) > 64:
                raise ToolInputError("Provide up to 64 groups.")
            for n, raw in enumerate(groups, 1):
                try:
                    group = DuplicateGroup.model_validate(raw)
                except ValueError:
                    raise ToolInputError("Use original, duplicates and reason.") from None
                if (
                    not 1 <= len(group.duplicates) <= 63
                    or not 1 <= len(group.reason.strip()) <= 240
                ):
                    raise ToolInputError("Use 1-63 duplicates and a short reason (1-240 chars).")
                for number in [group.original, *group.duplicates]:
                    if number < 1 or number > len(records):
                        raise ToolInputError("Use only numbers read from list_review_findings.")
                    fid, pid, project, title, state, _ = records[number - 1]
                    if (pid, fid) in used or state == "duplicate":
                        raise ToolInputError("A finding is repeated or already a duplicate.")
                    if len(rows) >= 128:
                        raise ToolInputError("Use no more than 128 records per proposal.")
                    used.add((pid, fid))
                    reason = group.reason.strip() if number == group.original else ""
                    rows.append({"cells": [str(n), project, title, pid, fid, reason]})
            partial = pages[-1]["more"]
            entry["view"] = {
                "scope": pages[-1]["scope"],
                "asOf": pages[-1]["asOf"],
                "columns": ["Group", "Project", "Title", "Project ID", "Finding ID", "Reason"],
                "metrics": [
                    {"label": k, "value": str(v)}
                    for k, v in (
                        ("Groups", len(groups)),
                        ("Possible duplicates", len(rows) - len(groups)),
                        ("Findings loaded", len(records)),
                    )
                ],
                "rows": rows,
                "more": partial,
                "note": "Model suggestions only. No analyst decisions changed.",
            }
            metrics.succeed({"rows": len(rows)})
            return {
                "groups": len(groups),
                "possibleDuplicates": len(rows) - len(groups),
                "loaded": len(records),
                "more": partial,
                "savedDecisions": 0,
            }


_TOOLS = {
    "compare_review_projects": (
        _Directory,
        "Current hypotheses, findings, facts and marked duplicates by project. Start at page 1.",
    ),
    "list_review_findings": (
        _Directory,
        "Read numbered existing findings including facts, project, title, review and severity. "
        "Read pages in order starting at 1 for duplicate analysis.",
    ),
    "list_review_facts": (
        _Directory,
        "List informational records with titles and review states. Start at page 1.",
    ),
    "list_review_hypotheses": (
        _Directory,
        "List current hypotheses with project, short statement, check and revision.",
    ),
    "suggest_duplicates": (
        _Suggestions,
        "Propose your own duplicate groups using numbers from list_review_findings this turn. "
        "Specify original, duplicates, reason per group. No changes are made.",
    ),
    "find_projects": (_Projects, "Find active projects by literal name substring and last update."),
    "get_checks": (
        _Period,
        "Latest check statuses and deadlines, plus completion and cost totals for 7 or 30 UTC "
        "days.",
    ),
    "get_runs": (
        _Period,
        "Finished run outcomes, failure categories, failed spend and duration for 7 or 30 UTC "
        "days.",
    ),
    "get_review_activity": (
        _Period,
        "Current review queue and human decision counts for 7 or 30 UTC days against the prior "
        "period.",
    ),
    "find_materials": (
        _Materials,
        "Project chat only. Search current material names by substring, exact revision and "
        "optional category: source, api, docs, architecture, engagement, diffs or other. "
        "Metadata only.",
    ),
    "prepare_report": (
        _Period,
        "Read figures for a 7 or 30 UTC day report. Draft the report in your answer. No "
        "document is saved.",
    ),
    "compare_activity": (
        _Period,
        "Compare 7 or 30 UTC days of known spend, coverage and runs vs the prior period by "
        "project, or by workflow in project chat.",
    ),
    "get_eval_leaderboard": (
        _Leaderboard,
        "All-projects chat only. Compare pass counts and costs in the latest compatible "
        "evaluation series, or supply an exact experiment ID to select a series.",
    ),
}


class ProjectAssistantFactory:
    ref = "project-assistant@1"
    exported_tools = frozenset(_TOOLS)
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
    ) -> Mapping[str, _Tool]:
        require_selected_tools(selected, self.exported_tools)
        client = self._clients(allocation_id, runtime_settings)
        resources.assistant_trace.enabled = True
        return {key: _TOOLS[key][0](key, _TOOLS[key][1], client, resources) for key in selected}
