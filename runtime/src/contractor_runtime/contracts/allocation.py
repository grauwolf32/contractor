"""Private Runtime protocol allocation models and validation."""

from __future__ import annotations

import hashlib
from typing import Any, Literal, Self

from pydantic import (
    Field,
    field_validator,
    model_validator,
)

from contractor_runtime.contracts.actions import ACTION_READERS, ActionMenu
from contractor_runtime.contracts.artifacts import (
    CHECKPOINT_NAMESPACE,
    PURPOSE_RESERVED_NAMESPACES,
    ArtifactRef,
    is_model_hidden_binding,
)
from contractor_runtime.contracts.base import (
    ARTIFACT_NAME_PATTERN,
    NAME_PATTERN,
    TerminationError,
    VersionedWireModel,
    WireModel,
    WireTimestamp,
    WorkerSessionMode,
    _require_resource_id,
    _require_text,
    normalize_run_metadata_labels,
)
from contractor_runtime.contracts.engagement_allocation import EngagementAllocationProjection
from contractor_runtime.contracts.registration import SandboxPin
from contractor_runtime.contracts.reports import PerformanceMetricsRequest
from contractor_runtime.contracts.settings import (
    AgentTemplateRef,
    CompactWorkerContextManagement,
    ResolvedAgentTemplate,
    ResolvedModelPolicy,
    ResolvedRuntimeConfigProvenance,
    ResolvedSkill,
    RuntimeSettings,
    WorkerContextManagement,
    WorkerRuntimeRef,
    _require_worker_compactor_policy,
    _require_worker_policy,
    _require_worker_summarizer_policy,
)
from contractor_runtime.contracts.workspace import AllocationWorkspaceSpec

# audit-check-results@1 collects through exactly these audit-results@2 tools.
AUDIT_COMPLETION_TOOLS = frozenset(
    {"read_audit_task", "submit_result", "submit_results", "evidence"}
)


class WorkerCompletionContract(WireModel):
    kind: Literal["audit-check-results@1"]
    context: ArtifactRef
    result_artifact: ArtifactRef

    @model_validator(mode="after")
    def validate_completion_refs(self) -> Self:
        self.context.require_exact()
        if (
            self.context.namespace != "inputs"
            or self.result_artifact.revision is not None
            or self.result_artifact.namespace == "inputs"
        ):
            raise ValueError("completion needs an exact Run context and a versionless output")
        return self

    def validate_allocation(
        self,
        namespace: str,
        template: ResolvedAgentTemplate,
        context_management: WorkerContextManagement,
    ) -> None:
        if self.result_artifact.namespace != namespace:
            raise ValueError("completion output is outside Worker namespace")
        selections = [
            selection
            for selection in template.toolsets
            if selection.ref.toolset_id == "audit-results"
        ]
        if (
            context_management.strategy == "terminal@1"
            or (template.summarizer is not None and context_management.strategy != "compact@1")
            or len(selections) != 1
            or selections[0].ref.version != "2"
            or sorted(selections[0].tools) != sorted(AUDIT_COMPLETION_TOOLS)
        ):
            raise ValueError(
                "Audit completion needs audit-results@2 with both tools "
                "and no terminal summarization"
            )


class WorkerHandle(WireModel):
    allocation_id: str
    agent_template_ref: AgentTemplateRef
    worker_runtime_ref: WorkerRuntimeRef
    agent_card: dict[str, Any]
    lease_expires_at: WireTimestamp

    @model_validator(mode="after")
    def validate_handle(self) -> Self:
        _require_text("allocationId", self.allocation_id)
        if not self.agent_card:
            raise ValueError("agentCard must not be empty")
        return self


def _validate_lifecycle(allocation_id: str, id_field: str, id_value: str) -> None:
    _require_text("allocationId", allocation_id)
    _require_text(id_field, id_value)


class ReleaseAllocationRequest(VersionedWireModel):
    allocation_id: str

    @field_validator("allocation_id")
    @classmethod
    def validate_allocation_id(cls, value: str) -> str:
        return _require_text("allocationId", value)


class PreparedDocument(WireModel):
    scope: Literal["reminder", "groups"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    progress: ArtifactRef | None = Field(default=None, exclude_if=lambda value: value is None)
    toolset: Literal["openapi@1", "likec4@1"]
    seed: ArtifactRef | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_seed(self) -> Self:
        if self.progress is not None:
            self.progress.require_exact()
            if self.scope is None or self.seed is None or self.progress.namespace == "inputs":
                raise ValueError(
                    "progress requires scope and a seeded document from a checked pass"
                )
        if self.seed is not None:
            self.seed.require_exact()
        return self


class HumanQuestionPolicy(WireModel):
    source_stage_execution_id: str
    options: list[str] = Field(min_length=2, max_length=8)

    @model_validator(mode="after")
    def check_form(self) -> Self:
        _require_resource_id("sourceStageExecutionId", self.source_stage_execution_id)
        if len(set(self.options)) != len(self.options) or any(
            len(option) > 64 or NAME_PATTERN.fullmatch(option) is None for option in self.options
        ):
            raise ValueError("Invalid owner choices")
        return self

    def binding(self, run_id: str, *, source: str | None = None) -> ArtifactRef:
        digest = hashlib.sha256(
            (run_id + chr(0) + (source or self.source_stage_execution_id)).encode()
        ).hexdigest()
        return ArtifactRef(namespace=CHECKPOINT_NAMESPACE, name="conversation-" + digest)


class WorkerCheckpoint(WireModel):
    mode: Literal["resume", "resume_and_ask", "capture", "fork", "join"]
    artifact: ArtifactRef

    @model_validator(mode="after")
    def check_ref(self) -> Self:
        if self.mode == "capture":
            if self.artifact.revision is not None:
                raise ValueError("Only a new checkpoint can be captured")
        else:
            self.artifact.require_exact()
        if self.artifact.namespace != CHECKPOINT_NAMESPACE:
            raise ValueError("Expected checkpoint namespace")
        return self


class AllocationSpec(VersionedWireModel):
    nullable_fields = frozenset({"workspace", "performance_metrics"})

    # Pydantic 2.13 silently ignores a disabled optional field-name alias.
    # Keeping this authority field's exact wire spelling makes other names unknown.
    sandbox_image: SandboxPin | None = Field(default=None, exclude_if=lambda x: x is None)
    engagement: EngagementAllocationProjection | None = None
    completion_contract: WorkerCompletionContract | None = None
    allocation_id: str
    run_id: str
    stage_execution_id: str
    logical_agent_name: str
    namespace: str
    memory_namespace: str | None = Field(default=None, exclude_if=lambda value: value is None)
    worker_session_mode: WorkerSessionMode
    context_management: WorkerContextManagement
    run_metadata_labels: dict[str, str]
    project_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    lease_expires_at: WireTimestamp
    agent_template: ResolvedAgentTemplate
    resolved_skills: list[ResolvedSkill] = Field(max_length=32)
    model_policy: ResolvedModelPolicy | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    summarizer_model_policy: ResolvedModelPolicy | None = None
    compactor_model_policy: ResolvedModelPolicy | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    runtime_settings: RuntimeSettings
    resolved_runtime_config_provenance: ResolvedRuntimeConfigProvenance
    ask_human: HumanQuestionPolicy | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    checkpoint: WorkerCheckpoint | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    action_menu: ActionMenu | None = Field(default=None, exclude_if=lambda value: value is None)
    prepared_document: PreparedDocument | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    workspace: AllocationWorkspaceSpec | None = None
    performance_metrics: PerformanceMetricsRequest | None = None

    @field_validator("compactor_model_policy", mode="before")
    @classmethod
    def require_compactor_policy_when_present(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("compactorModelPolicy must not be null")
        return value

    @field_validator("project_id")
    @classmethod
    def validate_project_id(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("projectId must not be null")
        return _require_resource_id("projectId", value)

    @field_validator("run_metadata_labels")
    @classmethod
    def validate_run_metadata_labels(cls, value: dict[str, str]) -> dict[str, str]:
        return normalize_run_metadata_labels(value)

    def _validate_materials(self, workspace: AllocationWorkspaceSpec) -> None:
        template = self.agent_template
        profile = template.sandbox_profile
        if (
            template.runtime.runtime_id,
            template.runtime.version,
            profile.sandbox_profile_id,
            profile.version,
        ) != ("adk", "1", "local-workdir", "1"):
            raise ValueError("workspace materials require a local-workdir ADK Worker")
        document = self.prepared_document
        seen: set[tuple[str, str]] = set()
        saves = False
        for selection in template.toolsets:
            ref = f"{selection.ref.toolset_id}@{selection.ref.version}"
            if ref == "filesystem@1":
                saves = "save_file" in selection.tools
                continue
            if ref == "workspace-changes@1":
                continue
            if ref == "text-artifacts@1" and set(selection.tools) == {"write_text_artifact"}:
                seen.add((self.namespace, "report"))
                continue
            if document is not None and ref == document.toolset:
                if {"finish_openapi_pass", "finish_likec4_pass"}.intersection(selection.tools):
                    seen.add((self.namespace, "progress"))
                if ref == "openapi@1" and "read_openapi_document" not in selection.tools:
                    continue
                if ref == "likec4@1" and "write_likec4" not in selection.tools:
                    continue
            raise ValueError("incompatible material tool selection")
        refs = [source.artifact for source in workspace.sources]
        for item in [*(workspace.files or ()), *(workspace.sets or ())]:
            if item.artifact is not None:
                refs.append(item.artifact)
            if item.output is not None:
                refs.append(ArtifactRef(namespace=self.namespace, name=item.output))
        if saves != any(f.output is not None for f in workspace.files or ()):
            raise ValueError("save_file requires declared editable materials")
        if workspace.state is not None:
            refs.append(workspace.state.artifact)
        if document is not None:
            seen.add(
                (self.namespace, "openapi" if document.toolset == "openapi@1" else "architecture")
            )
            if document.scope is not None and (
                len(workspace.sources) != 1 or (self.namespace, "progress") not in seen
            ):
                raise ValueError(
                    "document scope requires one prepared source and an incremental check"
                )
            if document.progress is not None:
                refs.append(document.progress)
            if document.seed is not None:
                refs.append(document.seed)
        for ref in refs:
            if (ref.namespace, ref.name) in seen or is_model_hidden_binding(
                ref.namespace, ref.name
            ):
                raise ValueError("workspace materials require distinct permitted bindings")
            seen.add((ref.namespace, ref.name))

    def _validate_checkpoint(self) -> None:
        if self.ask_human is None and self.checkpoint is None:
            return
        _require_resource_id("stageExecutionId", self.stage_execution_id)
        _require_resource_id("runId", self.run_id)
        t = self.agent_template
        allowed = {
            "run-artifacts": {"read_artifact", "list_artifacts", "write_artifact"},
            "text-artifacts": {"write_text_artifact"},
        }
        assignment = self.checkpoint
        fork = assignment is not None and assignment.mode in {"capture", "fork", "join"}
        if fork and assignment is not None:
            digest = hashlib.sha256(
                (self.run_id + chr(0) + self.stage_execution_id).encode()
            ).hexdigest()
            name = assignment.artifact.name
            allowed = {
                "text-artifacts": {"write_text_artifact"},
                "run-artifacts": {"write_artifact"},
            }
            branch = assignment.mode == "fork"
            if not branch:
                allowed["run-artifacts"].add("read_artifact")
            required = {"write_text_artifact", "write_artifact"} if branch else {"read_artifact"}
            if (
                self.context_management.strategy != "none"
                or len(name) != 77
                or not name.startswith("conversation-")
                or not set(name[13:]) <= set("0123456789abcdef")
                or (assignment.mode == "capture") != (name == "conversation-" + digest)
                or not any(required.intersection(selection.tools) for selection in t.toolsets)
            ):
                raise ValueError("Invalid fork assignment")
        if (
            (self.ask_human is None) != fork
            or self.worker_session_mode != "isolated"
            or not (
                self.context_management.strategy == "none"
                or (
                    isinstance(self.context_management, CompactWorkerContextManagement)
                    and not self.context_management.include_reasoning
                )
            )
            or self.workspace is not None
            or self.action_menu is not None
            or self.engagement is not None
            or self.prepared_document is not None
            or self.completion_contract is not None
            or (t.runtime.runtime_id, t.runtime.version) != ("adk", "1")
            or t.summarizer is not None
            or t.skills
            or any(
                s.ref.version != "1" or not set(s.tools) <= allowed.get(s.ref.toolset_id, set())
                for s in t.toolsets
            )
        ):
            raise ValueError("Invalid isolated author question policy")
        if self.ask_human is None:
            return
        if (self.stage_execution_id == self.ask_human.source_stage_execution_id) != (
            self.checkpoint is None
        ):
            raise ValueError("Mismatched checkpoint generation")
        if (
            self.checkpoint is not None
            and self.checkpoint.mode == "resume_and_ask"
            and self.context_management.strategy != "none"
        ):
            raise ValueError("Repeated questions require uncompressed history")
        if (
            self.checkpoint is not None
            and self.checkpoint.artifact.name != self.ask_human.binding(self.run_id).name
        ):
            raise ValueError("Mismatched checkpoint binding")

    @model_validator(mode="after")
    def validate_spec(self) -> Self:
        if self.memory_namespace is not None and (
            ARTIFACT_NAME_PATTERN.fullmatch(self.memory_namespace) is None
            or self.memory_namespace in PURPOSE_RESERVED_NAMESPACES
            or not any(
                (s.ref.toolset_id, s.ref.version) == ("memory-tools", "1") and s.tools
                for s in self.agent_template.toolsets
            )
        ):
            raise ValueError("memoryNamespace requires a valid namespace and memory-tools@1")
        uses_mcp = (
            self.agent_template.runtime.runtime_id == "adk"
            and self.agent_template.runtime.version == "1"
            and any(
                s.ref.toolset_id == "mcp" and s.ref.version == "1"
                for s in self.agent_template.toolsets
            )
        )
        mcp_refs = [
            ref
            for ref in self.resolved_runtime_config_provenance.runtime_credential_refs
            if ref.kind == "mcp-gateway-key@1"
        ]
        if uses_mcp != (self.runtime_settings.mcp is not None) or len(mcp_refs) != int(uses_mcp):
            raise ValueError(
                "MCP private settings and provenance require an eligible selected Worker"
            )
        profile = self.agent_template.sandbox_profile
        if self.sandbox_image is not None and (
            profile.sandbox_profile_id not in {"podman", "podman-network"} or profile.version != "1"
        ):
            raise ValueError("sandboxImage requires a Podman Worker")
        self._validate_checkpoint()
        template = self.agent_template
        selectors = [
            s
            for s in template.toolsets
            if (s.ref.toolset_id, s.ref.version) == ("action-selection", "1")
        ]
        if bool(selectors) != (self.action_menu is not None) or (
            selectors
            and (
                len(selectors) != 1
                or any(
                    s.ref.version != "1"
                    or not s.tools
                    or not set(s.tools) <= ACTION_READERS.get(s.ref.toolset_id, frozenset())
                    for s in template.toolsets
                    if s is not selectors[0]
                )
                or list(selectors[0].tools) != ["select_action"]
                or template.skills
                or (template.runtime.runtime_id, template.runtime.version) != ("adk", "1")
                or template.summarizer is not None
                or self.worker_session_mode != "isolated"
                or self.completion_contract is not None
            )
        ):
            raise ValueError("Action menu requires an isolated action selector")
        restricted = self.workspace is not None and self.workspace.files is not None
        if restricted and self.workspace is not None:
            self._validate_materials(self.workspace)
        elif any("save_file" in selection.tools for selection in self.agent_template.toolsets):
            raise ValueError("save_file requires declared editable materials")
        doc = self.prepared_document
        if doc is not None:
            operations = (
                {"upsert_openapi_path", "upsert_openapi_paths"}
                if doc.toolset == "openapi@1"
                else {"append_likec4", "replace_likec4"}
            )
            if (
                self.workspace is None
                or self.agent_template.runtime.runtime_id != "adk"
                or self.agent_template.runtime.version != "1"
                or ((doc.toolset == "likec4@1" or doc.scope is not None) and not restricted)
                or not any(
                    f"{s.ref.toolset_id}@{s.ref.version}" == doc.toolset
                    and operations.intersection(s.tools)
                    for s in self.agent_template.toolsets
                )
            ):
                raise ValueError(
                    "preparedDocument requires a matching document author and workspace"
                )
        assignment = self.engagement.http if self.engagement else None
        materials = self.runtime_settings.http_identities or {}
        identities = assignment.identities if assignment else []
        expected = {identity.id for identity in identities if identity.credential is not None}
        if set(materials) != expected:
            raise ValueError("engagement private material differs from assignment")
        for identity in identities:
            if identity.credential is None:
                continue
            material = materials[identity.id]
            if material.credential != identity.credential:
                raise ValueError("engagement private credential differs from assignment")
        if self.completion_contract is not None:
            self.completion_contract.validate_allocation(
                self.namespace, self.agent_template, self.context_management
            )
        elif any(
            selection.ref.toolset_id == "audit-results" and selection.ref.version == "2"
            for selection in self.agent_template.toolsets
        ):
            raise ValueError("audit-results@2 requires a trusted completion contract")
        for field, value in (
            ("allocationId", self.allocation_id),
            ("runId", self.run_id),
            ("stageExecutionId", self.stage_execution_id),
            ("namespace", self.namespace),
        ):
            _require_text(field, value)
        if NAME_PATTERN.fullmatch(self.logical_agent_name) is None:
            raise ValueError("logicalAgentName must be a name of at most 128 characters")
        if ARTIFACT_NAME_PATTERN.fullmatch(self.namespace) is None:
            raise ValueError(
                "namespace must be a portable ASCII Artifact name of 1 through 128 characters"
            )
        names = [skill.name for skill in self.resolved_skills]
        if names != sorted(set(names)):
            raise ValueError("resolvedSkills must be sorted and unique")
        if names != [skill.name for skill in self.agent_template.skills]:
            raise ValueError("resolvedSkills must exactly match AgentTemplate skills")
        self._validate_context_management()
        if self.agent_template.is_tool_worker:
            if (
                "model_policy" in self.model_fields_set
                or "summarizer_model_policy" in self.model_fields_set
                or "compactor_model_policy" in self.model_fields_set
                or "completion_contract" in self.model_fields_set
                or "llm_gateway_url" in self.runtime_settings.model_fields_set
                or self.runtime_settings.llm_gateway_url is not None
                or self.runtime_settings.llm_gateway_token is not None
                or self.resolved_runtime_config_provenance.llm_gateway_config is not None
                or self.resolved_runtime_config_provenance.llm_credential is not None
                or self.workspace is not None
                or self.completion_contract is not None
            ):
                raise ValueError(
                    "tool@1 allocation forbids model access, workspace and completion contracts"
                )
            return self
        if self.model_policy is None or self.runtime_settings.llm_gateway_url is None:
            raise ValueError("modeled allocation requires modelPolicy and llmGatewayUrl")
        if (
            self.agent_template.runtime.runtime_id == "planner"
            and self.agent_template.runtime.version == "1"
        ):
            if (
                self.model_policy.model_source is not None
                or not self.model_policy.max_output_tokens
                or not self.model_policy.max_model_calls
                or not self.model_policy.max_worker_calls
                or not self.model_policy.max_total_tokens
                or self.model_policy.max_tool_calls is not None
                or self.agent_template.toolsets
                or self.agent_template.skills
                or self.workspace is not None
                or self.summarizer_model_policy is not None
                or self.compactor_model_policy is not None
                or self.completion_contract is not None
                or self.engagement is not None
                or self.runtime_settings.telemetry is not None
                or self.runtime_settings.http_proxy is not None
                or self.runtime_settings.caido is not None
                or self.runtime_settings.interactsh is not None
                or self.runtime_settings.http_origin_target is not None
                or self.runtime_settings.http_identities
                or self.resolved_runtime_config_provenance.agent_labels
                or self.resolved_runtime_config_provenance.runtime_adapters
                or self.resolved_runtime_config_provenance.runtime_credential_refs
            ):
                raise ValueError("Planner allocation configuration is invalid")
        else:
            _require_worker_policy(
                self.model_policy,
                has_tools=bool(
                    self.agent_template.skills
                    or any(selection.tools for selection in self.agent_template.toolsets)
                ),
            )
        if self.summarizer_model_policy is not None:
            _require_worker_summarizer_policy(self.summarizer_model_policy)
        if isinstance(self.context_management, CompactWorkerContextManagement):
            if (
                self.model_policy.context_window_tokens is None
                or self.model_policy.max_output_tokens is None
            ):
                raise ValueError(
                    "compact@1 Worker modelPolicy requires contextWindowTokens and maxOutputTokens"
                )
            return self
        if (
            self.agent_template.summarizer is not None
            and self.agent_template.summarizer.cumulative_budget is not None
            and self.model_policy.max_total_tokens is not None
            and self.agent_template.summarizer.cumulative_budget
            >= self.model_policy.max_total_tokens
        ):
            raise ValueError(
                "Worker summarizer cumulativeBudget must be below effective Worker maxTotalTokens"
            )
        if (
            self.agent_template.summarizer is not None
            and self.model_policy.context_window_tokens is None
        ):
            raise ValueError("summarized effective Worker modelPolicy requires contextWindowTokens")
        return self

    def _validate_context_management(self) -> None:
        """Checks the one effective context branch (WRK-R184)."""
        strategy = self.context_management.strategy
        summarizer = self.agent_template.summarizer
        if strategy == "none" and summarizer is not None:
            raise ValueError("contextManagement none requires a template without summarizer")
        if strategy == "terminal@1" and (
            summarizer is None
            or self.agent_template.is_tool_worker
            or self.summarizer_model_policy is None
        ):
            raise ValueError(
                "contextManagement terminal@1 requires template summarizer behavior "
                "and summarizerModelPolicy"
            )
        if self.summarizer_model_policy is not None and strategy != "terminal@1":
            raise ValueError("summarizerModelPolicy requires terminal@1 context management")
        if strategy != "compact@1":
            if self.compactor_model_policy is not None:
                raise ValueError("compactorModelPolicy requires compact@1 context management")
            return
        if self.compactor_model_policy is None:
            raise ValueError("compact@1 requires compactorModelPolicy")
        _require_worker_compactor_policy(self.compactor_model_policy)
        if self.agent_template.is_tool_worker:
            raise ValueError("compact@1 requires a modeled ADK Worker")
        if self.worker_session_mode != "isolated":
            raise ValueError("compact@1 supports only isolated Worker sessions")


class PrepareAllocationResponse(VersionedWireModel):
    worker_handle: WorkerHandle


class FinalizeAllocationRequest(VersionedWireModel):
    allocation_id: str
    finalization_id: str
    deadline: WireTimestamp

    @model_validator(mode="after")
    def validate_finalize(self) -> Self:
        _validate_lifecycle(self.allocation_id, "finalizationId", self.finalization_id)
        return self


class AbortAllocationRequest(VersionedWireModel):
    allocation_id: str
    abort_id: str
    reason: TerminationError
    deadline: WireTimestamp

    @model_validator(mode="after")
    def validate_abort(self) -> Self:
        _validate_lifecycle(self.allocation_id, "abortId", self.abort_id)
        return self


class PrepareAllocationRequest(VersionedWireModel):
    spec: AllocationSpec
