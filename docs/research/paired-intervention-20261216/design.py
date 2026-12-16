"""Definitions of the four G44 ordinary Workflows. No case-specific branches."""

import json
import runpy
from pathlib import Path

HERE = Path(__file__).parent
PREV = runpy.run_path(str(HERE.parent / "long-reading-20261216" / "design.py"))
BUDGET = 983040
GRANT = BUDGET // 3
POLICY = "g44_review_ds"
ARMS = ("B", "S", "I", "X")
CHECKS = ARMS[1:]
PUBLISH = """ Write once with write_text_artifact, name report, media type text/plain in your own namespace, then finish. The first line must be ANSWER | value with just the requested short value if uniquely determined. If there is no unique answer, start with OPEN | - instead. Do not write ANSWER with a dash. Give decisive record IDs, intermediate results and a concise, checkable justification below. Explicitly label hypothetical conditions and never use them as facts. Use under 350 words. Only the result on the actual original counts."""
GOALS = {
    "B": """Standalone assignment, no prior reports. Read the entire source input once from the beginning. Solve its goal as accurately as possible from the stated record. Provide your best supported answer.""",
    "S": """Review assignment. Read draft (your previous answer) and the original source, both in full. Recheck your own derivation step by step against the source. Identify the weakest intermediate step, repeat its calculation, and state what the recheck showed. Keep or correct the answer as warranted.""",
    "I": """Standalone assignment, no prior reports. Read the full source from the start. Independently derive the result from scratch. Write out a reproducible sequence of intermediate values or witnesses before concluding. Use only the original. Do not seek any other report.""",
    "X": """Review assignment. Read draft (your previous answer) and the original source, both in full. Challenge its decisive inference by explicitly constructing the nearest possible counterexample. Change one choice or assumption at a time. Test the concrete alternative against the original constraints. Identify the decisive comparison and say exactly why the challenge succeeds or fails. If the draft says the goal is open, try to rule out one of its possible answers. Keep or correct the answer on the real inputs only.""",
    "end": """Decision task. Read all three named inputs in full: source, draft and review. Resolve the original question using the original evidence. Check each report's reasoning. Keep the draft if supported, change it if wrong and leave unresolved cases open. The reports share the same source. Agreement is not independent evidence. Do not treat any hypothetical modification as an observation.""",
}


def stage(mode):
    base = PREV["workflow"]("A")["spec"]["stages"]["finish"]
    base["objective"] = GOALS[mode] + PUBLISH
    base["tokenGrant"]["agents"]["worker"] = GRANT
    base["agents"]["worker"]["namespace"] = "review" if mode in CHECKS else "author"
    out = base["result"]["artifacts"]["report"]["from"]
    out["namespace"] = base["agents"]["worker"]["namespace"]
    ctx = base["context"]["artifacts"]
    if mode in ("S", "X", "end"):
        ctx["draft"] = {"namespace": "inputs", "name": "draft", "required": True}
    if mode == "end":
        ctx["review"] = {"namespace": "review", "name": "report", "required": True}
    if mode in CHECKS:
        del base["workflowOutputs"]
        base["on"]["succeeded"] = {"next": "decide"}
    return base


def workflow(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    w = PREV["workflow"]("A")
    w["metadata"]["name"] = "research-g44-" + arm.lower()
    spec = w["spec"]
    spec["executionConfig"]["workers"]["modelPolicy"] = POLICY + "@1"
    if arm == "B":
        spec["entryStage"] = "solve"
        spec["stages"] = {"solve": stage(arm)}
    else:
        spec["entryStage"] = "verify"
        spec["inputs"]["draft"] = {"required": True, "mediaTypes": ["text/plain"]}
        spec["stages"] = {"verify": stage(arm), "decide": stage("end")}
    spec["tokenBudget"]["maxTotalTokens"] = GRANT * len(spec["stages"])
    return w


def source(row):
    return PREV["source"](row)


if __name__ == "__main__":
    print(json.dumps({arm: workflow(arm) for arm in ARMS}, indent=2))
