"""Export only bounded late questions and their format, never expected answers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import controlled_runtime as control
import harness as h
from jsonschema import Draft202012Validator

SCHEMA_LABEL = "\nReturn futureAnswer as a JSON object matching this schema: "
SCHEMA_FIELDS = frozenset({"type", "additionalProperties", "required", "properties"})


def check_schema(schema):
    h.require(
        isinstance(schema, dict)
        and schema.get("type") == "object"
        and schema.get("additionalProperties") is False
        and isinstance(schema.get("properties"), dict)
        and bool(schema["properties"])
        and isinstance(schema.get("required"), list)
        and set(schema["required"]) == set(schema["properties"]),
        "late-answer schema must declare a closed complete object",
    )

    h.require(set(schema) == SCHEMA_FIELDS, "undeclared late-answer schema keyword")
    for field in schema["properties"].values():
        h.require(isinstance(field, dict), "invalid late-answer field schema")
        kind = field.get("type")
        allowed = {
            "string": {"type", "minLength"},
            "integer": {"type", "minimum"},
            "boolean": {"type"},
        }.get(kind)
        h.require(allowed is not None and set(field) <= allowed, "undeclared field schema keyword")
    Draft202012Validator.check_schema(schema)


def question_document(truth):
    h.require(set(truth) == control.CASES, "incomplete late-question matrix")
    questions = {}
    for name, case in sorted(truth.items()):
        schema = case["futureAnswerSchema"]
        check_schema(schema)
        h.require(
            Draft202012Validator(schema).is_valid(case["futureAnswer"]),
            "private late answer violates its declared format",
        )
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
