"""Bounded UTF-8 tools over one allocation-bound RunScope ArtifactClient."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from types import MappingProxyType
from typing import Any, Literal

from contractor_runtime import threads
from contractor_runtime.adapters import AdapterHandles
from contractor_runtime.adapters.host import EMPTY_ADAPTER_HANDLES
from contractor_runtime.artifacts import ArtifactClient, ArtifactValue
from contractor_runtime.contracts import RuntimeSettings
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.core.tool_metrics import ToolMetrics
from contractor_runtime.redaction import runtime_secrets
from contractor_runtime.strict_json import strict_json_loads
from contractor_runtime.toolsets.common.artifact_write import (
    BINDING_FORMAT,
    MEDIA_TYPE_FORMAT,
    definite_write_rejection,
    model_write_target,
    write_artifact_exact,
)
from contractor_runtime.toolsets.common.artifacts import (
    ArtifactClientFactory,
    _reject_unconfigured_client,
)
from contractor_runtime.toolsets.common.factory import require_metrics, require_selected_tools
from contractor_runtime.toolsets.common.finding_analysis import (
    MEDIA_TYPE as ANALYSIS_MEDIA_TYPE,
)
from contractor_runtime.toolsets.common.finding_analysis import (
    canonical_analysis,
)
from contractor_runtime.toolsets.common.resources import ToolResources
from contractor_runtime.toolsets.common.tool_base import ArtifactTool
from contractor_runtime.toolsets.common.versions import ModelArtifacts
from contractor_runtime.toolsets.text_artifacts.research import (
    MAX_REASON,
    ReadResearchContext,
    ResearchInputs,
    review_text,
)
from contractor_runtime.toolsets.text_artifacts.rules import RULE_TOOLS, Session
from contractor_runtime.workspace import AllocationWorkspace

MAX_TEXT_WRITE_BYTES = 1024 * 1024


class TextArtifactsToolsetFactory:
    """Construct only the explicitly selected ``text-artifacts@1`` tools."""

    ref = "text-artifacts@1"
    exported_tools = frozenset(
        {
            "write_text_artifact",
            "write_report",
            "read_research_context",
            "record_research_review",
            *RULE_TOOLS,
        }
    )
    infrastructure_channels = MappingProxyType({})

    def __init__(self, client_factory: ArtifactClientFactory | None = None) -> None:
        self._client_factory = client_factory or _reject_unconfigured_client

    async def probe(self) -> frozenset[str]:
        return self.exported_tools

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
        adapter_handles: AdapterHandles = EMPTY_ADAPTER_HANDLES,
        project_workspace: Any = None,
    ) -> Mapping[str, Any]:
        del run_id, workspace, adapter_handles
        require_selected_tools(selected, self.exported_tools)
        metrics = require_metrics(resources, "text-artifacts@1")
        client = ModelArtifacts(
            self._client_factory(allocation_id, runtime_settings), resources.selected_versions
        )
        secrets = runtime_secrets(runtime_settings)
        constructors = {
            "write_text_artifact": partial(WriteTextArtifactTool, client, namespace=namespace),
            "write_report": partial(WriteReportTool, client, namespace=namespace),
        }
        if {"read_research_context", "record_research_review"}.intersection(selected):
            inputs = ResearchInputs(client, resources)
            constructors["read_research_context"] = partial(ReadResearchContext, inputs)
            constructors["record_research_review"] = partial(
                RecordResearchReview, inputs, namespace=namespace
            )
        if RULE_TOOLS.keys() & set(selected):
            session = Session(
                client, namespace, resources, conditional="record_expectations" in selected
            )
            constructors.update({name: partial(cls, session) for name, cls in RULE_TOOLS.items()})
        return {name: constructors[name](metrics, secrets) for name in selected}


class WriteTextArtifactTool(ArtifactTool):
    result_correction_tool = True
    name = "write_text_artifact"
    description = f"""Create or update a UTF-8 artifact in the Worker's fixed namespace.

    Every write replaces the WHOLE document; it never appends. Include all prior
    content that must remain. For a final report, reconcile the required items
    against the task's public schema and inventory before saving; valid JSON
    alone does not prove complete coverage. JSON syntax errors return feedback
    before publication so you can correct the complete document.
    Runtime checks the last read or saved version. Read an existing destination
    before replacing it; a concurrent change requires another read.

    Args:
        name: Binding name within the Worker's namespace. {BINDING_FORMAT}
        text: Complete UTF-8 text, limited to 1 MiB after encoding.
        media_type: {MEDIA_TYPE_FORMAT}

    Returns:
        Saved artifact metadata including its exact revision, mediaType and size.
    """

    def __init__(
        self,
        client: ArtifactClient,
        metrics: ToolMetrics,
        secrets: tuple[str, ...],
        namespace: str,
    ) -> None:
        super().__init__(client, metrics, secrets)
        self._namespace = namespace

    async def __call__(
        self,
        name: str,
        text: str,
        media_type: str,
    ) -> dict[str, Any]:
        arguments = {
            "name": name,
            "media_type": media_type,
            "content": text,
        }
        with self._recorded(arguments) as call:
            target = model_write_target(self._namespace, name, media_type)
            expected_revision = self._client.versions.base(self._namespace, name)
            if not isinstance(text, str):
                raise ToolInputError("text must be a string")
            try:
                data = text.encode("utf-8")
            except UnicodeError:
                raise ToolInputError("text must be valid UTF-8") from None
            arguments["utf8_size"] = len(data)
            if len(data) > MAX_TEXT_WRITE_BYTES:
                raise ToolInputError("UTF-8 artifact text exceeds the 1 MiB tool limit")
            if media_type == ANALYSIS_MEDIA_TYPE:
                try:
                    data = await threads.to_thread_until_done(
                        lambda: canonical_analysis(text), name="finding-analysis-authoring"
                    )
                except ValueError:
                    raise ToolInputError("finding analysis is invalid") from None
            elif media_type == "application/json" or media_type.endswith("+json"):
                try:
                    await threads.to_thread_until_done(
                        lambda: strict_json_loads(text), name="text-artifact-json"
                    )
                except (ValueError, RecursionError):
                    raise ToolInputError(
                        "Invalid JSON document. Send one complete JSON value with unique keys "
                        "and no NaN/Infinity; every write replaces the whole artifact, "
                        "so include the full corrected document, not a trailing fragment."
                    ) from None
            self._client.versions.admit_write(target)
            result = await write_artifact_exact(
                self._client.client,
                target,
                data=data,
                media_type=media_type,
                expected_revision=expected_revision,
                max_bytes=MAX_TEXT_WRITE_BYTES,
                reject_first=definite_write_rejection,
                reject_replay=lambda error: (
                    definite_write_rejection(error) and error.code != "artifact_conflict"
                ),
            )
            self._client.versions.observe(result.artifact)
            serialized = (
                {
                    "artifact": result.artifact.model_dump(by_alias=True),
                    "mediaType": result.media_type,
                    "size": len(result.data),
                }
                if isinstance(result, ArtifactValue)
                else result.model_dump(by_alias=True)
            )
            call.succeed(
                {
                    "artifact": serialized["artifact"],
                    "mediaType": result.media_type,
                    "size": serialized["size"],
                }
            )
            return serialized


class WriteReportTool(WriteTextArtifactTool):
    name = "write_report"
    description = """Create or update the Markdown report in the Worker's fixed namespace.

    The destination binding is always report and the media type is text/markdown.
    Read an existing report before replacing it; Runtime checks the last read or
    saved version. A concurrent change requires another read.

    Args:
        text: Complete Markdown report, limited to 1 MiB after UTF-8 encoding.

    Returns:
        Saved artifact metadata including its exact revision, mediaType and size.
    """

    async def __call__(self, text: str) -> dict[str, Any]:
        return await super().__call__(name="report", text=text, media_type="text/markdown")


class RecordResearchReview(WriteTextArtifactTool):
    name = "record_research_review"
    description = f"""Record your evidence sufficiency decision for this exact state.
    Use sufficient with a current candidate key including @revision and one or more
    distinct observed check IDs without @revision. Use insufficient with an empty
    candidate and optionally cite observations. Explain why in 1-{MAX_REASON}
    characters. Returns the saved review binding."""

    def __init__(self, inputs: ResearchInputs, metrics, secrets, namespace: str):
        super().__init__(inputs.client, metrics, secrets, namespace)
        self.inputs = inputs

    async def __call__(
        self,
        decision: Literal["sufficient", "insufficient"],
        candidate: str,
        observations: list[str],
        reason: str,
    ) -> dict[str, Any]:
        view, pin = await self.inputs.load(review=True)
        text = review_text(view, pin, decision, candidate, observations, reason)
        return await super().__call__(name="review", text=text, media_type="application/json")
