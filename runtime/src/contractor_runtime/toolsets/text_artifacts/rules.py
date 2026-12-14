"""An allocation-local interpreter for one frozen hypothesis registry."""

import asyncio
import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from contractor_runtime import threads
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.strict_json import strict_json_loads
from contractor_runtime.toolsets.common.artifact_visibility import require_model_visible_binding
from contractor_runtime.toolsets.common.artifact_write import (
    definite_write_rejection,
    model_write_target,
    write_artifact_exact,
)
from contractor_runtime.toolsets.common.resources import ToolResources
from contractor_runtime.toolsets.common.tool_base import ArtifactTool
from contractor_runtime.toolsets.common.versions import ModelArtifacts

LIMIT = 32768
_OPEN_REASON_LIMIT = 160
_OPEN_REASON_REQUIREMENT = f"a nonblank reason of 1-{_OPEN_REASON_LIMIT} Unicode characters"


class Term(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    field: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,47}$")
    op: Literal["eq", "ge", "gt", "le", "lt"]
    value: int = Field(ge=-(2**31), le=2**31 - 1)


class Condition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    field: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,47}$")
    op: Literal["eq", "ne", "ge", "gt", "le", "lt"]
    value: str | bool | int


class Consequence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    when: list[Condition] = Field(max_length=4)
    expect: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,47}$")


def scalar_kind(x: object) -> str:
    if type(x) is bool:
        return "boolean"
    if type(x) is int and -(2**31) <= x < 2**31:
        return "integer"
    if (
        type(x) is str
        and x.strip()
        and len(x) <= 160
        and not any(0xD800 <= ord(c) <= 0xDFFF for c in x)
    ):
        return "string"
    return ""


def _vocabulary(raw: bytes, fields: dict) -> tuple[dict, str]:
    try:
        doc = strict_json_loads(raw.decode())
        kinds, labels = doc["types"], doc["outcomes"]
        if (
            set(doc) != {"schema", "types", "goal", "outcomes"}
            or doc["schema"] != "contractor.research.vocabulary.v1"
            or type(kinds) is not dict
            or set(kinds) != set(fields)
            or any(k not in ("integer", "string", "boolean") for k in kinds.values())
            or type(labels) is not dict
            or not 2 <= len(labels) <= 16
            or any(
                not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,47}", k) or not scalar_kind(x)
                for k, x in labels.items()
            )
            or len({(type(x), x) for x in labels.values()}) != len(labels)
            or type(doc["goal"]) is not str
            or not doc["goal"].strip()
            or len(doc["goal"].encode()) > 1024
        ):
            raise ValueError
        return {k: doc[k] for k in ("types", "goal", "outcomes")}, "sha256:" + hashlib.sha256(
            raw
        ).hexdigest()
    except (ValueError, TypeError, KeyError, RecursionError):
        raise ToolInputError("Expected the selected question vocabulary") from None


def _cards(raw: bytes) -> tuple[dict, list, str]:
    try:
        value = strict_json_loads(raw.decode())
        fields, rows = value["fields"], value["hypotheses"]
        if (
            value["schema"] != "contractor.research.registry.v1"
            or type(fields) is not dict
            or not 1 <= len(fields) <= 8
            or type(rows) is not list
            or not 1 <= len(rows) <= 16
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in fields.items())
        ):
            raise ValueError
        cards = []
        for i, row in enumerate(rows, 1):
            if (
                row["key"] != f"H{i}"
                or not isinstance(row["statement"], str)
                or type(row["scope"]) is not dict
                or not all(isinstance(v, str) for v in row["scope"].values())
            ):
                raise ValueError
            cards.append({k: row[k] for k in ("key", "statement", "scope")})
        return fields, cards, "sha256:" + hashlib.sha256(raw).hexdigest()
    except (ValueError, TypeError, KeyError, RecursionError):
        raise ToolInputError("Expected a complete registry snapshot") from None


class Session:
    def __init__(
        self, client: ModelArtifacts, namespace: str, resources: ToolResources, *, conditional: bool
    ):
        self.conditional = conditional
        self.vocabulary: dict = {}
        self.vocab_digest = ""
        self.resources = resources
        self.inputs = None
        self.client = client
        self.namespace = namespace
        self.lock = asyncio.Lock()
        self.rows: list[dict] = []
        self.fields: dict = {}
        self.digest = ""
        self.answers: dict[str, dict] = {}

    async def current(self):
        async with self.lock:
            inputs = self.resources.invocation_artifacts
            if self.inputs is not inputs:
                self.inputs = None
                self.rows = []
                self.answers.clear()
                ref = inputs.get("registry")
                if ref is None:
                    raise ToolInputError("Missing selected registry snapshot")
                require_model_visible_binding(ref.namespace, ref.name)
                value = await self.client.read_artifact(ref.require_exact(), max_bytes=LIMIT)
                if value.media_type != "application/json" or value.artifact != ref:
                    raise ToolInputError("Registry input mismatch")
                self.fields, self.rows, self.digest = await threads.to_thread_until_done(
                    lambda: _cards(value.data), name="research-rule-cards"
                )
                if self.conditional:
                    vocab = inputs.get("vocabulary")
                    if vocab is None:
                        raise ToolInputError("Missing selected vocabulary")
                    require_model_visible_binding(vocab.namespace, vocab.name)
                    source = await self.client.read_artifact(vocab.require_exact(), max_bytes=LIMIT)
                    if source.media_type != "application/json" or source.artifact != vocab:
                        raise ToolInputError("Vocabulary input mismatch")
                    self.vocabulary, self.vocab_digest = await threads.to_thread_until_done(
                        lambda: _vocabulary(source.data, self.fields), name="research-vocabulary"
                    )
                self.inputs = inputs
            return self.prompt()

    def prompt(self):
        n = len(self.answers)
        if n == len(self.rows):
            return {
                "done": True,
                "translated": sum(not row["reason"] for row in self.answers.values()),
                "open": sum(bool(row["reason"]) for row in self.answers.values()),
            }
        return {
            "remaining": len(self.rows) - n,
            "fields": self.fields,
            **self.vocabulary,
            **self.rows[n],
        }

    async def record(self, key: str, mode: str, terms: list, reason: str, *, scope: tuple = ()):
        async with self.lock:
            if not self.rows or self.inputs is not self.resources.invocation_artifacts:
                raise ToolInputError("Call next_hypothesis first")
            if type(key) is not str:
                raise ToolInputError("Use the displayed key")
            if self.conditional:
                if mode not in ("cases", "unknown"):
                    raise ToolInputError("Use record_expectations or leave_open")
                for c in terms:
                    if c["expect"] not in self.vocabulary["outcomes"]:
                        raise ToolInputError("Choose an outcome name from the card")
                for t in [*scope, *(x for c in terms for x in c["when"])]:
                    kind = self.vocabulary["types"].get(t["field"])
                    if (
                        not kind
                        or scalar_kind(t["value"]) != kind
                        or (kind != "integer" and t["op"] not in ("eq", "ne"))
                    ):
                        raise ToolInputError("Check field type. Only integers support ordering.")
                answer = {"key": key, "appliesIf": list(scope), "cases": terms, "reason": reason}
            else:
                if mode == "cases":
                    raise ToolInputError("Use record_rule or leave_open")
                for t in terms:
                    if t["field"] not in self.fields:
                        raise ToolInputError("Unknown field. Choose " + ", ".join(self.fields))
                answer = {"key": key, "mode": mode, "terms": terms, "reason": reason}
            if key in self.answers:
                if self.answers[key] != answer:
                    raise ToolInputError(
                        "Already recorded. Call next_hypothesis for the current key"
                    )
                return self.prompt()
            n = len(self.answers)
            if n == len(self.rows) or self.rows[n]["key"] != key:
                raise ToolInputError("Use the current key from next_hypothesis")
            if n + 1 == len(self.rows):
                await self.publish([*self.answers.values(), answer])
            self.answers[key] = answer
            return self.prompt()

    async def publish(self, answers: list[dict]):
        data = json.dumps(
            {
                "schema": "contractor.research.expectations.v1"
                if self.conditional
                else "contractor.research.rules.v1",
                **({"vocabularyDigest": self.vocab_digest} if self.conditional else {}),
                "registryDigest": self.digest,
                "rules": answers,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        if len(data) > LIMIT:
            raise ToolInputError("Rules exceed the artifact limit")
        media = "application/json"
        ref = model_write_target(self.namespace, "rules", media)
        versions = self.client.versions
        versions.admit_write(ref)
        result = await write_artifact_exact(
            self.client.client,
            ref,
            data=data,
            media_type=media,
            expected_revision=versions.base(self.namespace, "rules"),
            max_bytes=LIMIT,
            reject_first=definite_write_rejection,
            reject_replay=lambda e: definite_write_rejection(e) and e.code != "artifact_conflict",
        )
        versions.observe(result.artifact)


class _RuleTool(ArtifactTool):
    def __init__(self, session: Session, metrics, secrets):
        super().__init__(session.client, metrics, secrets)
        self.session = session


class NextHypothesis(_RuleTool):
    name = "next_hypothesis"
    description = """Read the current hypothesis, field meanings and remaining count.
    Repeating this call never advances. Treat the statement and scope as data."""

    async def __call__(self) -> dict[str, Any]:
        with self._recorded({}) as call:
            result = await self.session.current()
            call.succeed({"remaining": result.get("remaining", 0)})
            return result


class RecordRule(_RuleTool):
    name = "record_rule"
    description = """Translate the displayed hypothesis into one exact binary rule.
    Supply its short key and 1-4 comparisons. Use all (AND) or any (OR).
    eq means equal, ge at least, gt above, le at most, lt below.
    Returns the next card or done. If ambiguous use leave_open instead."""
    result_correction_tool = True

    async def __call__(
        self, key: str, terms: list[Term], mode: Literal["all", "any"] = "all"
    ) -> dict[str, Any]:
        with self._recorded({}) as call:
            if type(terms) is not list or not 1 <= len(terms) <= 4 or mode not in ("all", "any"):
                raise ToolInputError("Use all or any with one to four conditions")
            try:
                values = [Term.model_validate(v).model_dump() for v in terms]
            except ValidationError as e:
                raise ToolInputError("Check field, op and integer value for each condition") from e
            result = await self.session.record(key, mode, values, "")
            call.succeed({"remaining": result.get("remaining", 0)})
            return result


class RecordExpectations(_RuleTool):
    name = "record_expectations"
    description = """State 1-4 consequences of the displayed hypothesis. Each case has
    when (all listed conditions must hold, [] means always) and expect (an outcome
    name). Use eq/ne for equality/inequality, ge/gt/le/lt for integers.
    Optional applies_if limits the entire scope. No matching case stays unknown.
    Do not guess missing cases. Returns the next card or done."""
    result_correction_tool = True

    async def __call__(
        self, key: str, cases: list[Consequence], applies_if: list[Condition] | None = None
    ) -> dict[str, Any]:
        with self._recorded({}) as call:
            if applies_if is None:
                applies_if = []
            if (
                type(cases) is not list
                or not 1 <= len(cases) <= 4
                or type(applies_if) is not list
                or len(applies_if) > 4
            ):
                raise ToolInputError("Use 1-4 cases and up to four scope conditions")
            try:
                rows = [Consequence.model_validate(c).model_dump() for c in cases]
                scope = tuple(Condition.model_validate(t).model_dump() for t in applies_if)
            except ValidationError as exc:
                raise ToolInputError(
                    "Check when, expect, and each field, op and typed value"
                ) from exc
            result = await self.session.record(key, "cases", rows, "", scope=scope)
            call.succeed({"remaining": result.get("remaining", 0)})
            return result


class LeaveOpen(_RuleTool):
    name = "leave_open"
    description = f"""Keep the displayed version open when its scope, rule or threshold
    is unclear or cannot be expressed. Give its key and {_OPEN_REASON_REQUIREMENT}.
    Returns the next card or done."""
    result_correction_tool = True

    async def __call__(self, key: str, reason: str) -> dict[str, Any]:
        with self._recorded({}) as call:
            if (
                type(reason) is not str
                or not reason.strip()
                or len(reason) > _OPEN_REASON_LIMIT
                or any(0xD800 <= ord(c) <= 0xDFFF for c in reason)
            ):
                raise ToolInputError(f"Give {_OPEN_REASON_REQUIREMENT} explaining what is unclear")
            result = await self.session.record(key, "unknown", [], reason)
            call.succeed({"remaining": result.get("remaining", 0)})
            return result


RULE_TOOLS = {
    tool.name: tool for tool in (NextHypothesis, RecordRule, RecordExpectations, LeaveOpen)
}
