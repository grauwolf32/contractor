"""Author separate research identities from exact profile4/5 methods."""

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "configs/evals/long-source-cycle"
COMPACTION = {
    "strategy": "compact@1", "instructions": {"ref": "instructions/worker-compaction.md"},
    "includeReasoning": False, "contextWindowRatio": 0.125,
    "keepRecentGroups": 1, "maxCompactions": 8,
}
COMPACTOR = "compactor_qwen4_orcarouter_5b575331d2f5ddf4@1"


def load(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text())


def write(folder, name, document):
    path = OUTPUT / folder / (name + ".yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True))


def build():
    for arm, version, checker_version, generator_version in (("control", 4, 5, 3), ("candidate", 5, 10, 4)):
        profile = load(f"audit-profiles/hypothesis_source_cycle_v{version}.yaml")
        profile["metadata"] = {"name": f"eval-long-source-{arm}", "version": "1"}
        limits = profile["spec"]["limits"]
        limits.update(max_tasks=60, max_submitted_runs=60, max_hypotheses=40,
                      max_hypothesis_revisions=40, max_iterations=5,
                      max_tasks_per_iteration=12, deadline_seconds=21600)
        for role, base_name, base_version in (("check", "audit_source_check", checker_version), ("generate", "audit_hypothesis_source_generation", generator_version)):
            workflow = load(f"workflows/{base_name}_v{base_version}.yaml")
            name = f"eval-long-source-{arm}-{role}"
            workflow["metadata"] = {"name": name, "version": "1"}
            workflow["spec"]["executionConfig"]["workers"]["compactorModelPolicy"] = COMPACTOR
            workflow["spec"]["stageTimeoutSeconds"] = 3600
            for stage in workflow["spec"]["stages"].values():
                for agent in stage.get("agents", {}).values():
                    agent["contextManagement"] = copy.deepcopy(COMPACTION)
            profile["spec"]["workflows"][role]["ref"] = name + "@1"
            write("workflows", name, workflow)
        write("audit-profiles", f"eval-long-source-{arm}", profile)
        smoke = copy.deepcopy(profile)
        smoke["metadata"]["name"] += "-smoke"
        smoke["spec"]["limits"].update(max_tasks=4, max_submitted_runs=4,
                                         max_tasks_per_iteration=4, max_iterations=1)
        write("audit-profiles", f"eval-long-source-{arm}-smoke", smoke)


if __name__ == "__main__":
    build()
