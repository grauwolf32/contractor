"""Build two authored syntax-boundary cases; no old research position is replayed."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "configs/evals/long-source-summary24-repair"
OUTPUT = ROOT / "configs/evals/proposal-json-repair"
PREFIX = "lm_studio/qwen4-35b-a3b-abliterated@5b575331d2f5ddf4/"


def write(folder, name, value):
    path = OUTPUT / folder / (name + ".yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True))


def build():
    for role, alias, calls, output in (
        ("generate", "worker-model", 20, 32768),
        ("check", "audit-completion-model", 16, 16384),
    ):
        policy = "eval_proposal_json_" + role
        write(
            "model-policies",
            policy,
            {
                "apiVersion": "contractor/v1alpha1",
                "kind": "ModelPolicy",
                "metadata": {"name": policy, "version": "1"},
                "spec": {
                    "model": PREFIX + alias,
                    "temperature": 0.6,
                    "contextWindowTokens": 262144,
                    "maxOutputTokens": output,
                    "maxModelCalls": calls,
                    "maxToolCalls": 32,
                    "maxTotalTokens": 1000000,
                },
            },
        )
        workflow = yaml.safe_load(
            (
                BASE / "workflows" / f"eval-long-source24r-candidate-{role}.yaml"
            ).read_text()
        )
        name = "eval-proposal-json-" + role
        workflow["metadata"] = {"name": name, "version": "1"}
        workflow["spec"]["executionConfig"]["workers"]["modelPolicy"] = policy + "@1"
        workflow["spec"]["stageTimeoutSeconds"] = 600
        write("workflows", name, workflow)
    seed = {
        "statement": "For every integer input, clamp returns a value between zero and ten inclusive.",
        "scope": {"input": "integer", "function": "src/clamp.py:clamp"},
        "grounds": "The exact selected fixture implements min(10,max(0,value)); check this bounded source assertion.",
    }
    for field in ("work", "hypotheses"):
        profile = yaml.safe_load(
            (BASE / "audit-profiles/eval-long-source24r-candidate.yaml").read_text()
        )
        name = "eval-proposal-json-" + field
        profile["metadata"] = {"name": name, "version": "1"}
        spec = profile["spec"]
        spec.pop("continuation")
        for role in ("generate", "check"):
            spec["workflows"][role]["ref"] = "eval-proposal-json-" + role + "@1"
        alias = "bounded-clamp" if field == "work" else "fresh-clamp"
        spec["hypotheses"] = {alias: seed} if field == "work" else {}
        work = [
            {
                "key": "check-clamp",
                "workflow": "check",
                "hypothesis": alias,
                "objective": "Check only the pinned integer clamp bound using src/clamp.py.",
            }
        ]
        hypotheses = (
            "{}"
            if field == "work"
            else json.dumps({alias: seed}, separators=(",", ":"))
        )
        work_json = json.dumps(work, separators=(",", ":"))
        if field == "work":
            work_json = work_json.replace(',"workflow"', ' "workflow"', 1)
        else:
            hypotheses = hypotheses.replace(',"scope"', ' "scope"', 1)
        initial = {"hypotheses_json": hypotheses, "work_json": work_json}
        objective = (
            "This is an authored passive serialization-boundary qualification on a tiny synthetic fixture, "
            "not a new surface review. Read the required task/proposal context and selected source. "
            "The test requires exactly one intentional malformed-JSON tool call, followed by one explicit correction. "
            "For your FIRST submit_hypothesis_proposals call, copy these argument string VALUES literally, "
            "including the intentional JSON syntax defect: "
            + json.dumps(initial)
            + ". "
            "Do not pre-correct that first call. After the Runtime rejection, follow its diagnostic, "
            "correct the malformed JSON argument, and resubmit directly with the same intended assertion "
            "and one check. Do not narrate a repair, add hypotheses, drop the check, or repeat the invalid call. "
            "Finish normally after successful save. No active requests or code execution."
        )
        spec["initial_work"] = [
            {
                "key": "syntax-qualification",
                "workflow": "generate",
                "objective": objective,
            }
        ]
        spec["limits"].update(
            max_tasks=2,
            max_submitted_runs=2,
            max_tasks_per_iteration=2,
            max_iterations=1,
            batch_size=1,
            max_hypotheses=2,
            max_hypothesis_revisions=2,
            deadline_seconds=600,
        )
        write("audit-profiles", name, profile)


if __name__ == "__main__":
    build()
