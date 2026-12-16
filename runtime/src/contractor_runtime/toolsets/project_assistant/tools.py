"""Selected administrative views of the live allocation's own data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import Field, model_validator

from contractor_runtime.artifacts import ArtifactClient, ArtifactClientError
from contractor_runtime.contracts.base import WireModel, WireTimestamp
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


_TOOLS = {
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
