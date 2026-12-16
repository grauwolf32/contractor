"""Generate G43 ordinary Workflows, all with one final text publication."""

import json
import runpy
from pathlib import Path

HERE = Path(__file__).parent
PREV = runpy.run_path(str(HERE.parent / "branch-inquiry-20261216" / "design.py"))
BUDGET = 983040
ARMS = ("A", "S", "I", "C")
POLICY = "g43_solo_ds"
FINAL = """ Use write_text_artifact exactly once to submit your final text in your namespace, name report, media type text/plain. Start with one line ANSWER | value using only the requested short value if uniquely determined. If still unresolved, start with OPEN | - instead. The second line must be EVIDENCE | followed by the IDs of all records essential to the decision separated by spaces, with no brackets. Then justify the result in under 230 words with short exact quotes. Include critical conditions, corrections, and the strongest contrary evidence or the precise gap. A justified lack of a unique answer is OPEN. Do not equate reports about the same source with independent evidence. Finish after saving."""
SOLO = """Standalone assignment. No reports are assigned. Read the entire named source input once from the beginning in one call. Resolve its goal from the record."""
RECHECK = """ After the first read, form a tentative answer and identify its weakest step. As a separate action on the next turn use read_input on source again from the start, limit 400, to verify that step against the original. Recompute the decision, checking exceptions and missing premises. Correct the answer if needed."""
PAIR = """Decision task. Read both assigned notes using read_artifact on both exact references. Resolve the original goal independently from the original source and the notes. Check contradictions, missing premises and exceptions."""


def workflow(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    w = PREV["workflow"]("CR" if arm == "C" else "IR")
    w["metadata"]["name"] = "research-g43-" + arm.lower()
    spec = w["spec"]
    stages = spec["stages"]
    last = stages["finish"]
    if arm in ("A", "S"):
        spec["executionConfig"]["workers"]["modelPolicy"] = POLICY + "@1"
        spec["entryStage"] = "finish"
        spec["stages"] = {"finish": last}
        last["context"] = stages["capture"]["context"]
        last["tokenGrant"]["agents"]["worker"] = BUDGET
        last["objective"] = SOLO + (RECHECK if arm == "S" else "") + FINAL
    else:
        for name in ("left", "right"):
            stages[name]["objective"] += (
                " Cite the IDs of all decisive records. State your own decision at the very start as ANSWER | value with just the requested short value, or OPEN | - if it cannot be resolved."
            )
        last["objective"] = PAIR + FINAL
    return w


def source(row):
    return PREV["source"](row)


if __name__ == "__main__":
    print(json.dumps({arm: workflow(arm) for arm in ARMS}, indent=2))
