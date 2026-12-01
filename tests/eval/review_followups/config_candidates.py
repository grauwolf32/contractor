"""Add immutable report-contract callers without altering published I1/M1 definitions."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

GRAPH = Path(__file__).resolve().parents[1] / "graph_annotation_consumption"
sys.path.insert(0, str(GRAPH))
import prompt_candidates as previous  # noqa: E402 -- existing immutable caller composition

REPORT_INSTRUCTION = previous.I1_INSTRUCTION.replace(
    "`module/file.ext:10-18`. Check file length and coordinates; avoid basename-only",
    "`source:module/file.ext:10-18`. Prefix every file/line citation with source:.\n"
    "Use symbol:name for a symbol label, for example `symbol:package.handler`;\n"
    "attach line numbers only to a separate source: citation. Check file length\n"
    "and coordinates; avoid basename-only",
).replace(
    "impact with its required premise; never claim observed exploitation. Write None\n"
    "if no supported item remains.",
    "impact with its required premise; never claim observed exploitation.\n"
    "When no supported finding remains, the entire Findings section is exactly\n"
    "None or None. with no explanation, bullet or other content. Put the reason\n"
    "and its source citations under Controls or Gaps. Keep all three headings.\n"
    "An empty example is:\n"
    "## Findings\nNone\n## Controls\n"
    "Describe a shown control with a source: citation, or write None.\n"
    "## Gaps\nState the missing evidence and scope.\n"
    "The example is format only; it is not evidence about the supplied source.",
)


def definitions(policy_body):
    original = previous.definitions(policy_body)
    result = {"instructions/eval-i1-review-v3.md": REPORT_INSTRUCTION}
    for path, value in original.items():
        if not path.startswith(("agent-templates/eval_i1_", "workflows/eval_i1_")):
            continue
        candidate = copy.deepcopy(value)
        candidate["metadata"]["version"] = "3"
        if path.startswith("agent-templates/"):
            candidate["spec"]["instructions"]["ref"] = "instructions/eval-i1-review-v3.md"
        else:
            agent = candidate["spec"]["stages"]["review"]["agents"]["analyst"]
            agent["template"] = agent["template"].removesuffix("@2") + "@3"
        result[path.replace("_v2.yaml", "_v3.yaml")] = candidate
    return result


def write(root, policy_body):
    for name, value in definitions(policy_body).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    write(previous.r.REPO / "configs/evals/review-followups", {})
