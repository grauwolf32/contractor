"""Read exact selected check conclusions for the ordinary hypothesis producer."""

import hashlib
from functools import partial

import jcs
from jsonschema.exceptions import ValidationError

from contractor_runtime import threads
from contractor_runtime.contracts.artifacts import AUDIT_CONTEXT_NAMESPACE, ArtifactRef
from contractor_runtime.contracts.audit_documents import MAX_DOCUMENT_BYTES, decode_audit_document
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.common.tool_base import ArtifactTool
from contractor_runtime.toolsets.common.versions import SelectedVersions

MAX_RESULT_TEXT_BYTES = 192
MAX_RESULT_LIST_ITEMS = 1
MAX_RESULT_LIST_TEXT_BYTES = 64
MAX_RESULT_OVERVIEW_BYTES = 65536
MAX_QUALIFICATION_BYTES = 512


async def read_proposal_context(client, namespace, run_id):
    roles_value = await client.read_artifact(
        ArtifactRef(namespace=AUDIT_CONTEXT_NAMESPACE, name="hypothesis-proposals"),
        max_bytes=8192,
    )
    try:
        roles = decode_audit_document(
            roles_value.data, schema="contractor.audit.proposal-binding.v1"
        )
        target = ArtifactRef.model_validate(roles["result"])
        context_ref = ArtifactRef.model_validate(roles["context"]).require_exact()
        if (
            roles["run_id"] != run_id
            or target.namespace != namespace
            or target.revision is not None
            or context_ref.namespace != "inputs"
        ):
            raise ValueError("configured role")
    except (ValueError, TypeError, KeyError, RecursionError, ValidationError):
        raise ToolInputError("Invalid configured proposal role.") from None
    context = await client.read_artifact(context_ref, max_bytes=MAX_DOCUMENT_BYTES)
    try:
        trusted = await threads.to_thread_until_done(
            lambda: decode_audit_document(
                context.data, schema="contractor.audit.proposal-context.v1"
            ),
            name="audit-proposal-context",
        )
        if context.artifact != context_ref or trusted["run_id"] != run_id:
            raise ValueError("context identity")
    except (ValueError, TypeError, KeyError, RecursionError, ValidationError):
        raise ToolInputError("Invalid exact proposal context.") from None
    return roles, target, context, trusted


def _excerpt(text, maximum):
    # Include JSON escaping in the excerpt budget, even for control characters.
    if len(jcs.canonicalize(text)) <= maximum:
        return text, False
    low, high = 0, min(len(text), maximum)
    while low < high:
        middle = (low + high + 1) // 2
        if len(jcs.canonicalize(text[:middle])) <= maximum:
            low = middle
        else:
            high = middle - 1
    return text[:low], True


def _summary(item):
    result = {"author": item["author"], "truncated_fields": []}
    if "verdict" in item:
        result["verdict"] = item["verdict"]
    result["rationale"], clipped = _excerpt(item["rationale"], MAX_RESULT_TEXT_BYTES)
    if clipped:
        result["truncated_fields"].append("rationale")
    for field in ("tested_conditions", "limitations"):
        values = [
            _excerpt(text, MAX_RESULT_LIST_TEXT_BYTES)
            for text in item[field][:MAX_RESULT_LIST_ITEMS]
        ]
        result[field] = [text for text, _ in values]
        if len(item[field]) > MAX_RESULT_LIST_ITEMS or any(clipped for _, clipped in values):
            result["truncated_fields"].append(field)
    return result


def _direct_origins(item, candidates):
    if not candidates:
        return []
    found = {}
    for source in item["evidence"]:
        key = "material-" + hashlib.sha256(jcs.canonicalize(source)).hexdigest()
        if origin := candidates.get(key):
            found[origin["revision"]] = origin
    return list(found.values())


def _annotate(output):
    # Compare only actually cited revisions in selected, validated members.
    # Labels, equal digests and the position in the batch imply no chronology.
    latest = {}
    for row in output:
        for origin in (row["result"] or {}).get("_direct", []):
            binding = origin["binding"]
            latest[binding] = max(latest.get(binding, 0), origin["created_us"])
    for row in output:
        direct = (row["result"] or {}).pop("_direct", [])
        if direct:
            row["grounds"] = [f"g{origin['revision']}" for origin in direct]
            if any(origin["created_us"] < latest[origin["binding"]] for origin in direct):
                row["earlier_revision"] = True


class _Qualification:
    """One invocation-local candidate. A shared document can arrive out of order."""

    def __init__(self):
        self.index = None
        self.change = None

    def consider(self, index, summary, item):
        if self.index is not None and self.index <= index:
            return
        for field in ("limitations", "tested_conditions"):
            if field not in summary["truncated_fields"]:
                continue
            # Reserve the first clipped field even if the restoration cannot fit.
            self.index, self.change = index, None
            markers = [key for key in summary["truncated_fields"] if key != field]
            before = {field: summary[field], "truncated_fields": summary["truncated_fields"]}
            after = {field: item[field], "truncated_fields": markers}
            allowance = len(jcs.canonicalize(before)) + MAX_QUALIFICATION_BYTES
            if (
                sum(map(len, item[field])) <= allowance
                and len(jcs.canonicalize(after)) <= allowance
            ):
                self.change = after
            return

    def restore(self, overview, ordinary_bytes):
        if self.change is None:
            return
        row = overview["observations"][self.index]
        prior = row["result"]
        expanded = {**prior, **self.change}
        extra = len(jcs.canonicalize(expanded)) - len(jcs.canonicalize(prior))
        if ordinary_bytes + extra <= MAX_RESULT_OVERVIEW_BYTES:
            row["result"] = expanded


def _decode_result(value, material, checking, inputs, qualification):
    if (
        value.artifact.model_dump(exclude_none=True) != material["ref"]
        or value.media_type != material["media_type"]
        or len(value.data) != material["size_bytes"]
        or "sha256:" + hashlib.sha256(value.data).hexdigest() != material["digest"]
    ):
        raise ValueError("exact result mismatch")
    # Other ordinary Workflow outputs are valid research materials. This reader
    # only interprets our normalized result contract, never their provider format.
    if not checking:
        return None
    if value.media_type != "application/json":
        raise ValueError("checking result media")
    document = decode_audit_document(value.data, schema="contractor.audit.result.v1")
    # Cache only the small projection; never retain 32 whole result documents.
    items = []
    for item in document["items"]:
        task = item["origin"].get("task_id")
        if task in inputs:
            index, candidates = inputs[task]
            summary = _summary(item)
            if qualification is not None:
                qualification.consider(index, summary, item)
            items.append(
                {
                    "origin": item["origin"],
                    "_direct": _direct_origins(item, candidates),
                    **summary,
                }
            )
    return {"items": items}


def _observation_result(document, observation, original):
    matching = [
        item
        for item in document["items"]
        if item["origin"].get("task_id") == observation["task_id"]
    ]
    if len(matching) != 1 or original["scope_kind"] != "audit":
        raise ValueError("result task membership")
    item = matching[0]
    hypothesis = observation.get("hypothesis")
    expected = {key: hypothesis[key] for key in ("id", "revision")} if hypothesis else None
    if (
        item["origin"].get("audit_id") != original["scope_id"]
        or item["origin"].get("hypothesis") != expected
        or (hypothesis and hypothesis["origin"]["audit_id"] != original["scope_id"])
    ):
        raise ValueError("result assertion membership")
    return {key: value for key, value in item.items() if key != "origin"}


class ReadHypothesisResultsTool(ArtifactTool):
    name = "read_hypothesis_results"
    description = """Read exact checking outcomes selected for this hypothesis generation.

    One call returns every selected observation in accepted Task order, including
    earlier and newly settled checks. This bounded history is not complete coverage.
    Each item preserves its Task and exact hypothesis revision, technical gap,
    and accepted conclusion when available. A gap does not refute an assertion
    or erase an accepted conclusion. Summaries are excerpts: truncated_fields
    identifies omitted text. Use read_input(name=inputName) for the full selected material.
    Matching grounds identify direct references to the same exact input here.
    earlier_revision means another selected reference has a later revision.
    Missing links are unknown. Neither signal changes a judgment.
    Returns a short overview of up to 32 selected observations without modifying
    Tasks, results or hypotheses. Read exact details when an excerpt is insufficient.
    """

    def __init__(
        self,
        client,
        metrics,
        secrets,
        namespace,
        run_id,
        versions=None,
        *,
        restore_qualification=False,
    ):
        super().__init__(client, metrics, secrets)
        self._namespace, self._run_id = namespace, run_id
        self._restore_qualification = restore_qualification
        self._versions = versions if versions is not None else SelectedVersions()

    async def __call__(self) -> dict:
        with self._recorded({}) as call:
            _, _, context, trusted = await read_proposal_context(
                self._client, self._namespace, self._run_id
            )
            observations = trusted.get("observations", [])
            if len(observations) > 32:
                raise ToolInputError("Selected history exceeds 32 observations.")
            qualification = _Qualification() if self._restore_qualification else None
            members = {}
            for index, obs in enumerate(observations):
                if selected := trusted["materials"].get(obs["key"]):
                    key = jcs.canonicalize(selected)
                    members.setdefault(key, {})[obs["task_id"]] = (index, obs.get("direct_inputs"))
            output, decoded = [], {}
            inputs_by_name = {}
            for observation in observations:
                record = {"task_id": observation["task_id"], "result": None}
                hypothesis = observation.get("hypothesis")
                if hypothesis:
                    record["hypothesis"] = {key: hypothesis[key] for key in ("id", "revision")}
                    record["statement"], record["statement_truncated"] = _excerpt(
                        hypothesis["statement"], MAX_RESULT_TEXT_BYTES
                    )
                if "gap" in observation:
                    record["gap"] = observation["gap"]
                material = trusted["materials"].get(observation["key"])
                if material is not None:
                    ref = ArtifactRef.model_validate(material["ref"]).require_exact()
                    checking = (
                        "result"
                        in trusted["program"]["workflows"][observation["workflow"]]["outputs"]
                    )
                    key = (ref.namespace, ref.name, ref.revision, checking)
                    inputs = members[jcs.canonicalize(material)]
                    if key not in decoded:
                        value = await self._client.read_artifact(ref, max_bytes=MAX_DOCUMENT_BYTES)
                        try:
                            decoded[key] = await threads.to_thread_until_done(
                                partial(
                                    _decode_result, value, material, checking, inputs, qualification
                                ),
                                name="audit-proposal-result",
                            )
                        except (ValueError, TypeError, KeyError, RecursionError, ValidationError):
                            raise ToolInputError(
                                "Invalid exact selected checking result."
                            ) from None
                    if decoded[key] is None:
                        record["result_unavailable"] = "ordinary_material"
                    else:
                        try:
                            record["result"] = _observation_result(
                                decoded[key],
                                observation,
                                trusted["input_sources"][observation["key"]],
                            )
                        except (ValueError, TypeError, KeyError):
                            raise ToolInputError(
                                "Selected result does not match the checked Task."
                            ) from None
                    self._versions.observe(ref)
                    record["material_handle"] = observation["key"]
                    record["inputName"] = "material/" + observation["key"]
                    inputs_by_name[record["inputName"]] = ref
                output.append(record)
            _annotate(output)
            result = {
                "context": context.artifact.model_dump(exclude_none=True),
                "remaining_budget": trusted["remaining_budget"],
                "budget_is_frozen_snapshot": True,
                "history_is_bounded": True,
                "observation_count": len(observations),
                "observations": output,
            }
            ordinary_bytes = len(jcs.canonicalize(result))
            if ordinary_bytes > MAX_RESULT_OVERVIEW_BYTES:
                for row in output:
                    row.pop("grounds", None)
                    row.pop("earlier_revision", None)
                ordinary_bytes = len(jcs.canonicalize(result))
                if ordinary_bytes > MAX_RESULT_OVERVIEW_BYTES:
                    raise ToolInputError("Selected result summary exceeds its response bound.")
            if qualification is not None:
                qualification.restore(result, ordinary_bytes)
            # One frozen overview per invocation, bounded by its 32 observations.
            if self._versions.material_inputs and self._versions.material_inputs != inputs_by_name:
                raise ToolInputError("Selected input bindings changed within this invocation.")
            self._versions.material_inputs.update(inputs_by_name)
            call.succeed({"observations": len(output)})
            return result
