"""Clone the frozen32k research methods with a two-call compactor policy."""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "configs/evals/long-source-cycle-budget32k"
OUTPUT = ROOT / "configs/evals/long-source-summary24-repair"
POLICY = "eval_long_source_compactor_24krepair"


def write(folder, name, document):
    path = OUTPUT / folder / (name + ".yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True))


def build():
    policy = yaml.safe_load((BASE / "model-policies/eval_long_source_compactor_32k.yaml").read_text())
    policy["metadata"]["name"] = POLICY
    policy["spec"]["maxModelCalls"] = 2
    write("model-policies", POLICY, policy)
    for arm in ("control", "candidate"):
        profile = yaml.safe_load((BASE / "audit-profiles" / f"eval-long-source32k-{arm}.yaml").read_text())
        profile["metadata"]["name"] = f"eval-long-source24r-{arm}"
        for role in ("check", "generate"):
            workflow = yaml.safe_load((BASE / "workflows" / f"eval-long-source32k-{arm}-{role}.yaml").read_text())
            name = f"eval-long-source24r-{arm}-{role}"
            workflow["metadata"]["name"] = name
            workflow["spec"]["executionConfig"]["workers"]["compactorModelPolicy"] = POLICY + "@1"
            profile["spec"]["workflows"][role]["ref"] = name + "@1"
            write("workflows", name, workflow)
        write("audit-profiles", profile["metadata"]["name"], profile)
        smoke = copy.deepcopy(profile)
        smoke["metadata"]["name"] += "-smoke"
        smoke["spec"]["limits"].update(max_tasks=7, max_submitted_runs=7,
                                          max_tasks_per_iteration=7, max_iterations=1)
        write("audit-profiles", smoke["metadata"]["name"], smoke)


if __name__ == "__main__":
    build()
