"""Generate study-only open-reading manifests. No project key or answer is an input."""

import json
from pathlib import Path

HERE = Path(__file__).parent
POLICY = "g42_branch_ds"
BUDGET = 983040
ARMS = ("IR", "IF", "CR", "CF", "L")
AUTHOR = "Capture task. Use read_artifact once for the exact required source in inputs, name source, from its start. Read it all in a single batch. There is no report at this step."
BASE = """Independently resolve the stated goal. Identify the best explanation and a serious rival if supported. Check the original evidence and any missing premise."""
RIVAL = """Try to overturn the most natural answer to the stated goal. Investigate an alternative, exception or missing premise. Check the original evidence. If the natural answer survives, say why."""
REPORT = """ Write one concise report, under 240 words, with write_text_artifact, name notes, media type text/plain, in your assigned namespace. Restate the goal verbatim. Give at most two candidate explanations. For each, say what would distinguish it. Include short exact quotations for the decisive links and any contrary evidence. Distinguish the best answer from uncertainty. Do not invent a rival. Finish after saving."""
JOIN = """Decision task. Read the two assigned notes using read_artifact on both exact references before deciding. Address the original goal independently using available evidence. Check contradictions, missing premises, alternative explanations and scope. Write one text/plain report with write_text_artifact in your assigned namespace, name report. Start with ANSWER and a precise answer only if the goal is resolved. Otherwise start with OPEN and name the decisive gap. Include short exact quotations supporting the reasoning. Keep it under 220 words. Finish after saving."""


def workflow(key):
    if key not in ARMS[:-1]:
        raise ValueError(key)
    resume = key[1] == "R"
    names = ["capture", "left", "right", "finish"]
    stages = {}
    for i, name in enumerate(names):
        role = "author" if i in (0, 3) else "reader"
        space = "author" if i == 0 or i == 3 and resume else name
        objective = (
            AUTHOR
            if i == 0
            else JOIN
            if i == 3
            else (RIVAL if i == 2 and key[0] == "C" else BASE) + REPORT
        )
        stage = {
            "objective": objective,
            "instructions": {"ref": f"instructions/g42-{role}.md"},
            "planner": "passthrough@1",
            "agents": {"worker": {"template": f"g42_{role}@1", "namespace": space}},
            "tokenGrant": {
                "planner": 0,
                "agents": {"worker": BUDGET // 4},
                "verification": False,
            },
            "on": {
                "succeeded": {"next": names[i + 1]} if i < 3 else {"succeed": {}},
                "failed": {"fail": {}},
                "interrupted": {"fail": {}},
            },
        }
        if i == 0:
            stage["fork"] = {
                "count": 2,
                "branches": names[1:3],
                "join": {"worker": "finish", "resume": resume},
            }
            stage["context"] = {
                "artifacts": {
                    "source": {
                        "namespace": "inputs",
                        "name": "source",
                        "required": True,
                    }
                }
            }
        else:
            slot = "notes" if i < 3 else "report"
            stage["result"] = {
                "artifacts": {
                    slot: {
                        "required": True,
                        "mediaTypes": ["text/plain"],
                        "from": {"namespace": space, "name": slot},
                    }
                }
            }
        if i == 3:
            stage["workflowOutputs"] = {"result": "report"}
        stages[name] = stage
    return {
        "apiVersion": "contractor/v1alpha1",
        "kind": "Workflow",
        "metadata": {"name": "research-g42-" + key.lower(), "version": "1"},
        "spec": {
            "parameters": {},
            "inputs": {"source": {"required": True, "mediaTypes": ["text/plain"]}},
            "outputs": {"result": {"required": True, "mediaTypes": ["text/plain"]}},
            "stageTimeoutSeconds": 1200,
            "tokenBudget": {"maxTotalTokens": BUDGET},
            "executionConfig": {
                "workers": {
                    "llmGateway": "local-litellm@1",
                    "credential": "development-worker",
                    "modelPolicy": POLICY + "@1",
                }
            },
            "entryStage": "capture",
            "stages": stages,
        },
    }


def source(row):
    return "Goal\n" + row["goal"] + "\n\nMaterial\n" + row["material"]


if __name__ == "__main__":
    print(json.dumps({arm: workflow(arm) for arm in ARMS[:-1]}, indent=2))
