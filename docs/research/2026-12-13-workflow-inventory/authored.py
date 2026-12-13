"""Count authored selections in trusted Git trees, never in the deployment."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import PurePosixPath

import yaml


def git(*args):
    return subprocess.check_output(["git", *args])


def selection(counts, role, leaf):
    counts[role] += 1
    counts.update(f"{role}.{key}" for key in leaf)
    if leaf == {"summarizerModelPolicy": "summarizer@1"}:
        counts[f"{role}.summaryOnly"] += 1


def overrides(counts, scope, patch):
    for role in ("planner", "workers"):
        if role in patch:
            selection(counts, f"{scope}.{role}", patch[role])
    for leaf in patch.get("agents", {}).values():
        selection(counts, f"{scope}.agent", leaf)


def inspect(counts, spec):
    config = spec.get("executionConfig", {})
    overrides(counts, "workflow", config)
    for patch in config.get("stages", {}).values():
        overrides(counts, "stage", patch)
    for stage in spec["stages"].values():
        counts["stages"] += 1
        counts["primary." + stage.get("planner", "operation")] += 1
        counts["session." + stage.get("session", "omitted")] += 1
        n = len(stage.get("agents", {}))
        counts["multi" if n > 1 else "single" if n else "noWorker"] += 1
        actions = stage["on"]
        if actions["failed"] != actions["interrupted"]:
            counts["different"] += 1
        for outcome, action in actions.items():
            if "escalate" in action:
                counts["escalate." + outcome] += 1
                patch = action["escalate"]
                if "planner" in patch:
                    counts["nested." + patch["planner"]] += 1
                overrides(counts, outcome, patch.get("executionConfig", {}))


def inventory(revision):
    rev = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    cohorts = {"shipped": "configs/workflows", "examples": "configs/examples",
               "e2e": "configs/e2e/workflows", "scan": "configs/scan/workflows",
               "evalSources": "configs/evals"}
    for cohort, root in cohorts.items():
        counts, versions, names = Counter(), set(), set()
        for filename in git("ls-tree", "-r", "--name-only", rev, root).decode().splitlines():
            path = PurePosixPath(filename)
            if path.suffix != ".yaml" or (cohort == "evalSources" and path.parent.name != "workflows"):
                continue
            obj = rev + ":" + filename
            if int(git("cat-file", "-s", obj)) > 4 << 20:
                raise ValueError(f"Oversize file in {cohort}")
            doc = yaml.load(git("cat-file", "blob", obj), Loader=yaml.BaseLoader)
            if doc["kind"] != "Workflow":
                raise ValueError(f"Unexpected document in {cohort}")
            counts["documents"] += 1
            name = doc["metadata"]["name"]
            names.add(name)
            versions.add((name, doc["metadata"]["version"]))
            inspect(counts, doc["spec"])
        print(cohort, json.dumps(dict(counts, names=len(names), versions=len(versions))
                                 if counts else None, sort_keys=True))
    for cohort in ("managed", "runPins", "auditPins", "evalPins"):
        print(cohort, "null")


if __name__ == "__main__":
    inventory(sys.argv[1])
