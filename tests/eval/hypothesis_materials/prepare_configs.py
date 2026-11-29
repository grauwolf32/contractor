"""Author opt-in immutable configs from the existing configured worker policy."""

from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import recipe

WORK = recipe.ROOT.parents[2]
PROTOCOL = """Proposal tool argument contract:

hypotheses_json is a JSON object keyed by local hypothesis aliases, never a list.
Each value requires statement (string), scope (object whose values are strings),
and grounds (string). Scope is never a string and must not be omitted: use keys
such as actor, operation and conditions to bound the assertion. sources is an
optional list of exact handle keys from the proposal context materials map.
Those opaque handles are not Artifact paths. Omit sources if uncertain; do not
invent aliases. Existing context materials do not need selected_materials_json.
Only use that optional argument for additional discovered own-Run materials.
work_json must be the JSON array string [] for this generation-only assignment,
never an object. Save up to eight hypotheses; do not create checking work.

Read a tool rejection as a contract error. Check the required value types and
exact selected handles before correcting, rather than repeatedly changing prose.
For read_artifact, use namespace/name for a fresh read, or send only the exact
returned cursor for continuation. Never edit a cursor or combine it with other
selectors. After a successful proposal save, finish; no further tool call is
needed just to restate the saved output.
"""


def prepare(projection):
    base = projection["workerPolicy"]["body"]
    policy = copy.deepcopy(base)
    policy.update(maxModelCalls=32, maxToolCalls=64, maxTotalTokens=2_000_000)
    agent = recipe.decode(
        (WORK / "configs/agent-templates/audit_hypothesis_generator.yaml").read_bytes()
    )
    agent["metadata"] = {"name": "eval_hypothesis_generator", "version": "1"}
    workflow = recipe.decode(
        (WORK / "configs/workflows/audit_hypothesis_generation.yaml").read_bytes()
    )
    workflow["metadata"] = {"name": "eval-hypothesis-materials", "version": "1"}
    spec = workflow["spec"]
    spec["stageTimeoutSeconds"] = 3600
    spec["inputs"] = {
        k: v
        for k, v in spec["inputs"].items()
        if k in ["material", "context", "analysis"]
    }
    spec["inputs"]["material"] = {"required": True, "mediaTypes": ["text/plain"]}
    spec["executionConfig"]["workers"]["modelPolicy"] = "eval-hypothesis-materials@1"
    stage = spec["stages"]["generate"]
    stage["objective"] = (
        "Propose up to eight useful distinct scoped hypotheses from the selected exact material; qualify inference,save hypotheses and empty work"
    )
    stage["agents"]["generator"]["template"] = "eval_hypothesis_generator@1"
    stage["context"]["artifacts"] = {
        k: v for k, v in stage["context"]["artifacts"].items() if k in spec["inputs"]
    }
    stage["context"]["artifacts"]["material"]["required"] = True
    program = {
        "schema": "contractor.audit.program.v1",
        "inputs": {"material": {"required": True, "media_types": ["text/plain"]}},
        "workflows": {
            "generate": {
                "ref": "eval-hypothesis-materials@1",
                "inputs": {
                    "material": {"source": "audit-input", "name": "material"},
                    "context": {"source": "task-context"},
                    "analysis": {"source": "prior-results"},
                },
                "parameters": {},
                "outputs": {"proposals": "proposals"},
                "max_attempts": 1,
            }
        },
        "hypotheses": {},
        "initial_work": [
            {
                "key": "initial-generation",
                "workflow": "generate",
                "objective": recipe.OBJECTIVE,
            }
        ],
        "limits": {
            "max_tasks": 1,
            "max_iterations": 1,
            "max_tasks_per_iteration": 1,
            "batch_size": 1,
            "max_submitted_runs": 1,
            "max_attempts": 1,
            "deadline_seconds": 4500,
            "max_evidence_bytes": 8388608,
            "max_hypotheses": 8,
            "max_hypothesis_revisions": 8,
            "max_hypothesis_bytes": 262144,
        },
        "policy": {"active_operations": "prohibited"},
    }
    documents = {
        "model-policies/eval_hypothesis_materials.yaml": {
            "apiVersion": "contractor/v1alpha1",
            "kind": "ModelPolicy",
            "metadata": {"name": "eval-hypothesis-materials", "version": "1"},
            "spec": policy,
        },
        "agent-templates/eval_hypothesis_generator.yaml": agent,
        "workflows/eval_hypothesis_materials.yaml": workflow,
        "audit-profiles/eval_hypothesis_materials.yaml": {
            "apiVersion": "contractor/v1alpha1",
            "kind": "AuditProfile",
            "metadata": {"name": "eval-hypothesis-materials", "version": "1"},
            "spec": program,
        },
    }

    # Version1 was published for the first development probe. Keep it exact;
    # the reviewed protocol clarification receives fresh immutable identities.
    instructions = "instructions/eval-hypothesis-generator-v2.md"
    candidate_agent = copy.deepcopy(agent)
    candidate_agent["metadata"]["version"] = "2"
    candidate_agent["spec"]["instructions"]["ref"] = instructions
    candidate_workflow = copy.deepcopy(workflow)
    candidate_workflow["metadata"]["version"] = "2"
    candidate_stage = candidate_workflow["spec"]["stages"]["generate"]
    candidate_stage["instructions"]["ref"] = instructions
    candidate_stage["agents"]["generator"]["template"] = "eval_hypothesis_generator@2"
    documents["agent-templates/eval_hypothesis_generator_v2.yaml"] = candidate_agent
    documents["workflows/eval_hypothesis_materials_v2.yaml"] = candidate_workflow

    for condition in recipe.CONDITIONS:
        selected = copy.deepcopy(program)
        selected["inputs"] = {
            name: {"required": True, "media_types": ["text/plain"]}
            for name in recipe.CONDITIONS
        }
        selected["workflows"]["generate"]["inputs"]["material"]["name"] = condition
        selected["workflows"]["generate"]["ref"] = "eval-hypothesis-materials@2"
        documents[
            "audit-profiles/eval_hypotheses_" + condition.replace("-", "_") + ".yaml"
        ] = {
            "apiVersion": "contractor/v1alpha1",
            "kind": "AuditProfile",
            "metadata": {"name": "eval-hypotheses-" + condition, "version": "1"},
            "spec": selected,
        }
    return documents


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-projection", type=Path, required=True)
    args = parser.parse_args()
    root = WORK / "configs/evals/hypothesis-materials"
    for name, doc in prepare(
        recipe.decode(args.policy_projection.read_bytes())
    ).items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(doc, indent=2) + "\n")
    target = root / "instructions/eval-hypothesis-generator-v2.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    original = (WORK / "configs/instructions/audit-hypothesis-generator.md").read_text()
    target.write_text(original + "\n" + PROTOCOL)
    (recipe.ROOT / "rubric.json").write_text(json.dumps(recipe.RUBRIC, indent=2) + "\n")
    (recipe.ROOT / "source-pins.json").write_text(
        json.dumps(recipe.source_pins(), indent=2) + "\n"
    )
    print(
        "Prepared exact configured-model clone with explicit bounded research budgets"
    )
