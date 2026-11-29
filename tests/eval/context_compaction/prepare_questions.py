"""Export only bounded late questions and their format, never expected answers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import controlled_runtime as control
import harness as h

SCHEMA_LABEL = "\nReturn futureAnswer as a JSON object matching this schema: "


def question_document(truth):
    h.require(set(truth) == control.CASES, "incomplete late-question matrix")
    questions = {}
    for name, case in sorted(truth.items()):
        schema = h.future_answer_validator(case).schema
        prompts = case["futureQuestions"]
        h.require(
            isinstance(prompts, list)
            and bool(prompts)
            and all(isinstance(prompt, str) and prompt.strip() for prompt in prompts),
            "invalid late question",
        )
        question = " ".join(prompts) + SCHEMA_LABEL + h.encoded(schema).decode()
        h.require(len(question) <= control.MAX_QUESTION_CHARACTERS, "late question exceeds bound")
        questions[name] = question
    document = {"schemaVersion": "context-compaction-probes/v1", "questions": questions}
    h.require(
        len(h.encoded(document)) <= control.MAX_QUESTIONS_BYTES, "question document exceeds bound"
    )
    return document


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    h.require(
        not any(output.is_relative_to(h.ROOT / name) for name in ["visible", "catalog"]),
        "late questions must remain evaluator-private",
    )
    _, _, truth = h.fixtures()
    raw = h.encoded(question_document(truth))
    os.umask(0o077)
    output.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(raw)
    # Exercise the exact isolated Runtime reader before deploying the document.
    control.load_questions(output, h.digest(raw))
    print(json.dumps({"sha256": h.digest(raw), "sizeBytes": len(raw)}))


if __name__ == "__main__":
    main()
