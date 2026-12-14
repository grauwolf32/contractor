"""Typed local producer output; persisted identities belong to the Audit owner."""

import json
from itertools import islice
from types import MappingProxyType

import jcs
from jsonschema.exceptions import ValidationError

from contractor_runtime import threads
from contractor_runtime.artifacts import ArtifactAPIError
from contractor_runtime.contracts import ArtifactRef
from contractor_runtime.contracts.artifacts import AUDIT_CONTEXT_NAMESPACE
from contractor_runtime.contracts.audit_documents import decode_audit_document
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.core.tool_errors import ToolResultDiagnostic
from contractor_runtime.redaction import runtime_secrets
from contractor_runtime.strict_json import (
    DuplicateJSONKey,
    NonStandardJSONConstant,
    strict_json_loads,
)
from contractor_runtime.toolsets.audit_results.proposal_context import (
    ReadHypothesisResultsTool,
    read_proposal_context,
)
from contractor_runtime.toolsets.common.argument_diagnostics import argument_details, json_type
from contractor_runtime.toolsets.common.artifact_visibility import require_model_visible_binding
from contractor_runtime.toolsets.common.artifact_write import (
    definite_write_rejection,
    write_artifact_exact,
)
from contractor_runtime.toolsets.common.factory import require_selected_tools
from contractor_runtime.toolsets.common.tool_base import ArtifactTool
from contractor_runtime.toolsets.common.versions import SelectedVersions


class _ProposalArgumentError(ToolInputError, ToolResultDiagnostic):
    def __init__(self, field, expected, actual):
        super().__init__(
            "Provide the declared JSON shape: hypotheses_json is an encoded object; "
            "each hypothesis requires statement/grounds strings and a scope object "
            "with string values; work_json is an encoded array. Correct the indicated field."
        )
        self.model_details = argument_details(field, expected_type=expected, actual_type=actual)


class _ProposalBindingError(ToolInputError, ToolResultDiagnostic):
    def __init__(self, field, message):
        super().__init__(message)
        self.model_details = argument_details(field)


def _decode_proposal_argument(value: str, field: str, kind: str):
    """Explain a strict rejection without copying supplied text or parser messages."""
    if len(value.encode()) > 1 << 20:
        raise ValueError("proposal argument bytes")
    try:
        return strict_json_loads(value)
    except json.JSONDecodeError as error:
        cause = f"Invalid JSON at line {error.lineno}, column {error.colno}."
    except DuplicateJSONKey:
        cause = "Remove duplicate object keys from this argument."
    except NonStandardJSONConstant:
        cause = "Replace non-standard JSON constants with valid JSON values."
    raise _ProposalBindingError(
        field,
        f"{field} must encode one complete JSON {kind}. {cause} "
        "Correct this argument and call submit_hypothesis_proposals again; "
        "send the corrected arguments directly instead of narrating the repair.",
    ) from None


def _proposal_schema_error(error):
    """Project one owning-validator failure; never copy supplied keys or native text.

    The schema union may report failures from other document branches. Only the
    selected proposals branch participates. Inspect at most128 direct failures;
    unrecognized/deeper/domain failures keep the ordinary generic rejection.
    This explains a rejection already made by the shared validator, not a second
    validator or an alternative accepting path.
    """
    branches = error.schema.get("oneOf", []) if isinstance(error.schema, dict) else []
    branch = next(
        (index for index, value in enumerate(branches) if value.get("$ref") == "#/$defs/proposals"),
        None,
    )
    if branch is None:
        return ToolInputError("Invalid proposal content or selected binding.")
    for issue in islice(error.context, 128):
        if tuple(issue.absolute_schema_path)[:2] != ("oneOf", branch):
            continue
        path = tuple(issue.absolute_path)
        if len(path) == 2 and path[0] == "hypotheses" and issue.validator == "additionalProperties":
            return _ProposalBindingError(
                "hypotheses_json[<name>]",
                "A hypothesis accepts statement, scope, grounds and optional sources and parent. "
                "Remove extra properties; place checking instructions in work_json.",
            )
        handle_field = None
        if len(path) == 4 and path[0] == "hypotheses" and path[2] == "sources":
            handle_field = "hypotheses_json[<name>].sources[<item>]"
        elif len(path) == 4 and path[0] == "work" and path[2] == "inputs":
            handle_field = "work_json[<item>].inputs[<slot>]"
        if handle_field and issue.validator in {"type", "pattern", "not", "maxLength"}:
            return _ProposalBindingError(
                handle_field,
                "Use one exact opaque material handle from the proposal context or your "
                "selected_materials_json map. Do not supply a path, Artifact object or array.",
            )
        field = expected = None
        if path == ("hypotheses",):
            field, expected = "hypotheses_json", "object"
        elif path == ("work",):
            field, expected = "work_json", "array"
        elif len(path) >= 2 and path[0] == "hypotheses":
            field, expected = "hypotheses_json[<name>]", "object"
            if len(path) >= 3:
                expected = {
                    "statement": "string",
                    "scope": "object",
                    "grounds": "string",
                    "sources": "array",
                }.get(path[2])
                if expected is None:
                    continue
                field += "." + path[2]
                if len(path) > 3:
                    if path[2] != "scope":
                        continue
                    field += "[<field>]"
                    expected = "string"
            elif issue.validator == "required" and isinstance(issue.instance, dict):
                missing = next(
                    (key for key in ("statement", "scope", "grounds") if key not in issue.instance),
                    None,
                )
                if missing is not None:
                    field += "." + missing
                    expected = "object" if missing == "scope" else "string"
                    return _ProposalArgumentError(field, expected, None)
        elif len(path) == 2 and path[0] == "work" and type(path[1]) is int:
            field, expected = "work_json[<item>]", "object"
        if field is not None and issue.validator == "type":
            return _ProposalArgumentError(field, expected, json_type(issue.instance))
    return ToolInputError("Invalid proposal content or selected binding.")


class SubmitHypothesisProposalsTool(ArtifactTool):
    name = "submit_hypothesis_proposals"
    description = """Save proposed hypotheses and optional checks as an ordinary Run output.

    Read the configured proposal context and relevant exact materials first.
    Its remaining_budget is a frozen Server snapshot: tasks already includes this
    producer, and submitted_runs subtracts all reserved attempts. Fit the entire
    package into tasks, hypotheses and hypothesis_revisions; never guess counters.
    Byte and Run capacity are informative, not a reservation or guarantee: the
    Server rechecks final assembled bytes and current limits at atomic intake.
    hypotheses_json is a JSON-encoded object mapping local names to hypotheses.
    Every hypothesis requires statement and grounds strings and a scope object
    whose values are strings (for example actor, operation and conditions).
    Optional sources list exact opaque context material handles, not Artifact paths.
    Optional parent names one pinned program hypothesis or another local alias
    from this submission. With policy.hypothesis_tree=single_seed every proposal
    requires parent. Link each family to the sole pinned alias, refinements to
    local aliases. Otherwise omit parent for a root. Do not send IDs or revisions.
    A parent records derivation only and contributes no supporting evidence.
    work_json is a JSON-encoded array (use [] when no checks are proposed),
    whose entries contain key/workflow/objective,
    optional hypothesis alias and inputs mapping checking slots to handles.
    Use a local hypothesis name from hypotheses_json or a pinned program alias.
    Choose a checking workflow from the context program. Omit system-owned inputs
    such as task-context: the Server binds them. Override only declared audit-input
    or task-input slots, with one exact material handle per slot, not a path/object.
    selected_materials_json is a JSON-encoded object mapping optional new handles
    to selected own-Run namespace/name materials,
    such as snapshots selected with the Project Findings reader. Existing context
    materials need no additional selection. Authored assertion scope is required;
    persisted Artifact scope, IDs/revisions/origin are assigned by the Server. Repeated calls
    keep prior selected materials; Runtime manages correction preconditions.
    Empty hypotheses and work express a successful decision to stop.
    Returns saved proposal metadata; hypotheses are published after Run success.
    """

    def __init__(self, client, metrics, secrets, namespace, run_id, versions=None):
        super().__init__(client, metrics, secrets)
        self._namespace = namespace
        self._run_id = run_id
        self._versions = versions if versions is not None else SelectedVersions()

    async def __call__(
        self,
        hypotheses_json: str,
        work_json: str,
        selected_materials_json: str = "{}",
    ) -> dict:
        with self._recorded({}) as call:
            roles, target, context, trusted = await read_proposal_context(
                self._client, self._namespace, self._run_id
            )
            expected_revision = self._versions.base(target.namespace, target.name)
            prior = None
            try:
                prior = await self._client.read_artifact(target, max_bytes=1 << 20)
            except ArtifactAPIError as error:
                if error.code != "artifact_not_found":
                    raise
            try:
                selected = await threads.to_thread_until_done(
                    lambda: _decode_proposal_argument(
                        selected_materials_json, "selected_materials_json", "object"
                    ),
                    name="audit-proposal-selection-argument",
                )
                if not isinstance(selected, dict) or len(selected) > 32:
                    raise ValueError("selection shape")
                selected = {
                    key: self._versions.resolve(value).model_dump(exclude_none=True)
                    for key, value in selected.items()
                }
                if prior is not None:
                    saved = strict_json_loads(prior.data.decode())
                    previous = saved.get("selected_materials", {})
                    if any(k in selected and selected[k] != v for k, v in previous.items()):
                        raise ValueError("selection handle changed")
                    selected = previous | selected
                if len(selected) > 32:
                    raise ValueError("selection bound")
                known_inputs = {jcs.canonicalize(m["ref"]) for m in trusted["materials"].values()}
                metadata = {}
                for handle, value in selected.items():
                    ref = ArtifactRef.model_validate(value)
                    ref.require_exact()
                    require_model_visible_binding(ref.namespace, ref.name)
                    if (
                        ref.namespace == AUDIT_CONTEXT_NAMESPACE
                        or (ref.namespace == "inputs" and ref.name == roles["context"]["name"])
                        or (ref.namespace == target.namespace and ref.name == target.name)
                    ):
                        raise ValueError("system or cyclic selection")
                    if ref.namespace == "inputs" and jcs.canonicalize(value) not in known_inputs:
                        raise ValueError("unselected system input")
                    exact = await self._client.read_artifact_metadata(ref)
                    metadata[handle] = {
                        "scope_kind": "run",
                        "scope_id": self._run_id,
                        "ref": exact.artifact.model_dump(by_alias=True, exclude_none=True),
                        # The private API deliberately hides digest; its fixed width
                        # suffices for the early byte bound. Server derives identity.
                        "digest": "sha256:" + "0" * 64,
                        "media_type": exact.media_type,
                        "size_bytes": exact.size,
                    }
                data = await threads.to_thread_until_done(
                    lambda: assemble_proposals(
                        hypotheses_json,
                        work_json,
                        context.data,
                        selected_materials_json=jcs.canonicalize(selected).decode(),
                        selected_metadata=metadata,
                    ),
                    name="audit-proposal-assembly",
                )
            except ToolInputError:
                raise
            except (ValueError, TypeError, KeyError, UnicodeError, ValidationError):
                raise ToolInputError("Invalid proposal content or selected binding.") from None
            if prior is not None and prior.data == data:
                self._versions.observe(prior.artifact)
                result = {
                    "artifact": prior.artifact.model_dump(by_alias=True),
                    "mediaType": prior.media_type,
                    "size": len(data),
                }
                call.succeed(result)
                return result
            self._versions.admit_write(target)
            saved = await write_artifact_exact(
                self._client,
                target,
                data=data,
                media_type="application/json",
                expected_revision=expected_revision,
                max_bytes=1 << 20,
                reject_first=definite_write_rejection,
                reject_replay=lambda error: (
                    definite_write_rejection(error) and error.code != "artifact_conflict"
                ),
            )
            self._versions.observe(saved.artifact)
            result = {
                "artifact": saved.artifact.model_dump(by_alias=True),
                "mediaType": saved.media_type,
                "size": len(data),
            }
            call.succeed({"artifact": result["artifact"], "size": len(data)})
            return result


def assemble_proposals(
    hypotheses_json: str,
    work_json: str,
    context: bytes,
    *,
    selected_materials_json: str = "{}",
    selected_metadata: dict | None = None,
) -> bytes:
    if len(hypotheses_json.encode()) + len(work_json.encode()) > 1 << 20:
        raise ValueError("proposal bytes")
    trusted = decode_audit_document(context, schema="contractor.audit.proposal-context.v1")
    seeds = _decode_proposal_argument(hypotheses_json, "hypotheses_json", "object")
    work = _decode_proposal_argument(work_json, "work_json", "array")
    selected = _decode_proposal_argument(
        selected_materials_json, "selected_materials_json", "object"
    )
    value = {"schema": "contractor.audit.proposals.v1", "hypotheses": seeds, "work": work}
    if selected:
        value["selected_materials"] = selected
    data = jcs.canonicalize(value)
    try:
        proposed = decode_audit_document(data, schema="contractor.audit.proposals.v1")
    except ValidationError as error:
        raise _proposal_schema_error(error) from None
    remaining = trusted["remaining_budget"]
    if len(work) > remaining["tasks"]:
        raise _ProposalBindingError(
            "work_json",
            f"The frozen Audit snapshot permits at most {remaining['tasks']} new Tasks. "
            "Reduce this entire package before saving; do not split it into repeated calls. "
            "Saving a correction replaces this Run output and does not reserve capacity.",
        )
    hypothesis_capacity = min(remaining["hypotheses"], remaining["hypothesis_revisions"])
    if len(seeds) > hypothesis_capacity:
        raise _ProposalBindingError(
            "hypotheses_json",
            f"The frozen Audit snapshot permits at most {hypothesis_capacity} new hypotheses. "
            "Reduce hypotheses and their associated checks together, or save an empty "
            "decision. The Server rechecks current capacity at atomic intake.",
        )
    materials = dict(trusted["materials"])
    original_by_local = {
        jcs.canonicalize(m["ref"]): trusted["input_sources"][key] for key, m in materials.items()
    }
    distinct = {jcs.canonicalize(m) for m in trusted["input_sources"].values()}
    for key, ref in proposed.get("selected_materials", {}).items():
        if key in materials or selected_metadata is None or key not in selected_metadata:
            raise ValueError("unknown or colliding selected material")
        material = selected_metadata[key]
        original = original_by_local.get(jcs.canonicalize(ref), material)
        distinct.add(jcs.canonicalize(original))
        materials[key] = material
    if len(distinct) > 32 or sum(map(len, distinct)) > 1 << 20:
        raise ValueError("cumulative material limit")
    for seed in seeds.values():
        if any(handle not in materials for handle in seed.get("sources", [])):
            raise _ProposalBindingError(
                "hypotheses_json[<name>].sources",
                "Copy exact material handles from the proposal context or your "
                "selected_materials_json map; every source must be selected.",
            )
    program = trusted["program"]
    if (
        len(data) > 1 << 20
        or len(seeds) + len(work) > 128
        or set(seeds) & set(program["hypotheses"])
        or any(len(jcs.canonicalize(seed)) > 32768 for seed in seeds.values())
    ):
        raise ValueError("proposal bounds or alias collision")
    aliases = set(seeds) | set(program["hypotheses"])
    # Each link ends at a pinned root, a local root or an already verified path.
    single_seed = program["policy"].get("hypothesis_tree") == "single_seed"
    verified = set(program["hypotheses"])
    for start in seeds:
        current = start
        path = set()
        while current is not None and current not in verified:
            if current not in seeds or current in path:
                raise _ProposalBindingError(
                    "hypotheses_json[<name>].parent",
                    "Use a local or pinned hypothesis alias without cycles.",
                )
            path.add(current)
            current = seeds[current].get("parent")
        if single_seed and current is None:
            raise _ProposalBindingError(
                "hypotheses_json[<name>].parent",
                "Every hypothesis requires parent. Set each family's parent to the sole "
                "pinned alias in program.hypotheses and each refinement's parent to its "
                "local family alias. Resubmit the corrected package.",
            )
        verified.update(path)
    keys, contents = set(), set()
    for item in proposed["work"]:
        if item["key"] in keys:
            raise ValueError("duplicate work key")
        keys.add(item["key"])
        binding = program["workflows"].get(item["workflow"])
        if binding is None:
            raise _ProposalBindingError(
                "work_json[<item>].workflow",
                "Use an exact workflow alias declared in the context program.",
            )
        if "proposals" in binding["outputs"]:
            raise _ProposalBindingError(
                "work_json[<item>].workflow",
                "Proposed work cannot call a hypothesis producer. Choose a checking or "
                "supporting workflow from the context program.",
            )
        if "hypothesis" in item and (
            item["hypothesis"] not in aliases
            or "result" not in binding["outputs"]
            or not any(source["source"] == "task-context" for source in binding["inputs"].values())
        ):
            raise _ProposalBindingError(
                "work_json[<item>].hypothesis",
                "Use a local hypothesis name from hypotheses_json or a pinned program "
                "alias, with a workflow declaring result output and task-context input.",
            )
        for slot, handle in item.get("inputs", {}).items():
            mapping = binding["inputs"].get(slot)
            if mapping is None:
                raise _ProposalBindingError(
                    "work_json[<item>].inputs[<slot>]",
                    "Use only input slots declared by the selected workflow "
                    "in the context program.",
                )
            if mapping["source"] not in {"audit-input", "task-input"}:
                raise _ProposalBindingError(
                    "work_json[<item>].inputs[<slot>]",
                    "Remove this system-owned input override. The Server binds task-context "
                    "and other system inputs; override only audit-input or task-input slots.",
                )
            if handle not in materials:
                raise _ProposalBindingError(
                    "work_json[<item>].inputs[<slot>]",
                    "Copy an exact material handle from the proposal context or your "
                    "selected_materials_json map; this input must be selected.",
                )
            if mapping["source"] == "audit-input":
                media = materials[handle]["media_type"]
                allowed = program["inputs"][mapping["name"]]["media_types"]
                if (
                    media not in allowed
                    and "*/*" not in allowed
                    and media.split("/")[0] + "/*" not in allowed
                ):
                    raise _ProposalBindingError(
                        "work_json[<item>].inputs[<slot>]",
                        "Select a material whose media type is allowed by this audit input "
                        "in the context program.",
                    )
        hypothesis = item.get("hypothesis")
        assertion = ["local", seeds[hypothesis]] if hypothesis in seeds else hypothesis
        content = jcs.canonicalize(
            [item["workflow"], item["objective"], item.get("inputs", {}), assertion]
        )
        if content in contents:
            raise _ProposalBindingError(
                "work_json[<item>]",
                "Remove identical work from this batch. Renaming a work key or local "
                "hypothesis does not create a new check; retain distinct conditions explicitly.",
            )
        contents.add(content)
    return data


class AuditProposalsToolsetFactory:
    ref = "audit-proposals@1"
    restore_qualification = False
    exported_tools = frozenset({"submit_hypothesis_proposals", "read_hypothesis_results"})
    infrastructure_channels = MappingProxyType({})

    def __init__(self, client_factory):
        self._client_factory = client_factory

    async def probe(self):
        return self.exported_tools if self._client_factory is not None else frozenset()

    async def create_selected(
        self, *, selected, allocation_id, namespace, runtime_settings, resources, **kwargs
    ):
        require_selected_tools(selected, self.exported_tools)
        classes = {
            "submit_hypothesis_proposals": SubmitHypothesisProposalsTool,
            "read_hypothesis_results": ReadHypothesisResultsTool,
        }
        return {
            name: classes[name](
                self._client_factory(allocation_id, runtime_settings),
                resources.metrics,
                runtime_secrets(runtime_settings),
                namespace,
                kwargs["run_id"],
                resources.selected_versions,
                **(
                    {
                        "cursors": resources.artifact_cursors,
                        "restore_qualification": self.restore_qualification,
                    }
                    if name == "read_hypothesis_results"
                    else {}
                ),
            )
            for name in selected
        }


class QualifiedProposalsToolsetFactory(AuditProposalsToolsetFactory):
    """Pinned presentation variant with identical tools and access."""

    ref = "audit-proposals@2"
    restore_qualification = True
