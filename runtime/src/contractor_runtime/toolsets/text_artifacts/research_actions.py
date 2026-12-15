"""Model judgements in, one SOP-R42 result for the selected action out."""

import hashlib
import json
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.text_artifacts.rules import scalar_kind

MAX_ACTION_BYTES = 32768
_ID = r"^[A-Za-z_][A-Za-z0-9_]{0,47}$"


class Forecast(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    check: str = Field(pattern=_ID)
    value: str | bool | int | None = None
    unknown: str | None = Field(default=None, max_length=160)
    outside: str | None = Field(default=None, max_length=160)


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    rule: str = Field(max_length=1024)
    assumptions: str = Field(max_length=512)
    scope: str = Field(max_length=256)
    forecasts: list[Forecast] = Field(min_length=1, max_length=24)


def _require_text(value: str, limit: int, field: str, *, optional: bool = False) -> None:
    if (
        not isinstance(value, str)
        or (not optional and not value.strip())
        or any(0xD800 <= ord(c) <= 0xDFFF for c in value)
        or len(value.encode()) > limit
    ):
        raise ToolInputError(f"Check {field} (at most {limit} UTF-8 bytes)")


def _result(view: dict, reason: str, kind: str, **payload: object) -> str:
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 160:
        raise ToolInputError("Explain the decision in 1-160 characters")
    doc = {
        "schema": "contractor.research.result.v1",
        **{k: view[k] for k in ("turn", "action", "target")},
        "kind": kind,
        "reason": reason,
        **payload,
    }
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    _require_text(text, MAX_ACTION_BYTES, "result")
    return text


def outcome_domain(values: list) -> set[tuple[type, object]]:
    if (
        not isinstance(values, list)
        or not 2 <= len(values) <= 16
        or not all(map(scalar_kind, values))
    ):
        raise ToolInputError("Invalid outcome domain")
    domain = {(type(x), x) for x in values}
    if len(domain) != len(values):
        raise ToolInputError("Duplicate outcomes")
    return domain


def observation_options(view: dict, invocation_id: str, state_digest: str) -> dict[str, object]:
    """Rebuild the same menu only for this logical invocation and exact selected row."""
    if not invocation_id or view["actionKind"] != "observe":
        raise ToolInputError("Expected an assigned observation")
    outcome_domain(view["outcomes"])
    encoded = json.dumps([invocation_id, state_digest, view["target"]]).encode()
    prefix = hashlib.sha256(encoded).hexdigest()[:16]
    return {f"{prefix}-{i}": value for i, value in enumerate(view["outcomes"], 1)}


def observation_text(view: dict, reason: str, observed: object) -> str:
    if view["actionKind"] != "observe":
        raise ToolInputError("Expected an observation action")
    if observed is None:
        return _result(view, reason, "inconclusive")
    material = view["material"]
    if material is None or (isinstance(material, str) and not material.strip()):
        raise ToolInputError("No matching material. Supply only a reason.")
    domain = outcome_domain(view["outcomes"])
    if not scalar_kind(observed) or (type(observed), observed) not in domain:
        kinds = ", ".join(sorted({scalar_kind(v) for _, v in domain}))
        raise ToolInputError(
            f"Use a listed JSON value of type {kinds}. Pass booleans and integers without "
            "quotes. Quote only string outcomes. Omit observed if inconclusive."
        )
    return _result(view, reason, "reading", observed=observed)


def _questions(view: dict) -> list[dict]:
    # The first proposal freezes the public menu. Later proposals only add columns.
    source = view["source"]
    rows = view["checks"] or (source.get("checks") if isinstance(source, dict) else None)
    if not isinstance(rows, list) or not 1 <= len(rows) <= 24:
        raise ToolInputError("Expected 1-24 public checks")
    seen = set()
    for q in rows:
        if (
            not isinstance(q, dict)
            or not all(
                isinstance(q.get(k), str) and re.fullmatch(_ID, q[k]) for k in ("id", "group")
            )
            or q["id"] in seen
        ):
            raise ToolInputError("Invalid check ID or group, or duplicate check ID")
        seen.add(q["id"])
        _require_text(q.get("question"), 512, "question")
        outcome_domain(q.get("outcomes"))
    return rows


def _column(proposal: Proposal, domains: dict) -> dict:
    cells = {}
    for forecast in proposal.forecasts:
        key = forecast.check
        if key in cells or key not in domains:
            raise ToolInputError("Use each supplied check ID exactly once")
        cell = forecast.model_dump(exclude_none=True, exclude={"check"})
        if len(cell) != 1:
            raise ToolInputError(f"Supply exactly one of value, unknown or outside for {key}")
        kind, value = next(iter(cell.items()))
        if kind == "value":
            if (type(value), value) not in domains[key]:
                raise ToolInputError(f"Use an exact typed outcome for {key}")
        elif not value.strip():
            raise ToolInputError(f"Explain {kind} for {key}")
        cells[key] = cell
    if cells.keys() != domains.keys():
        raise ToolInputError(
            "Missing forecasts for " + ", ".join(sorted(domains.keys() - cells.keys()))
        )
    return cells


def candidates_text(view: dict, reason: str, candidates: list[Proposal]) -> str:
    if view["actionKind"] not in ("explore", "refine"):
        raise ToolInputError("Expected an exploration or refinement")
    if (
        not isinstance(candidates, list)
        or len(candidates) > 2
        or len(view["candidates"]) + len(candidates) > 16
    ):
        raise ToolInputError("Supply at most two alternatives within the 16 version limit")
    if not candidates:
        return _result(view, reason, "inconclusive")
    rows = _questions(view)
    domains = {q["id"]: outcome_domain(q["outcomes"]) for q in rows}
    initial = not view["checks"]
    if initial != (not view["candidates"]):
        raise ToolInputError("Inconsistent existing research table")
    additions = []
    columns = {}
    for index, value in enumerate(candidates, 1):
        try:
            proposal = Proposal.model_validate(value)
        except ValidationError as error:
            issue = error.errors(include_input=False, include_context=False, include_url=False)[0]
            location = ".".join(map(str, issue["loc"]))
            raise ToolInputError(
                f"Check candidate {index} at {location}: {issue['type']}"
            ) from None
        _require_text(proposal.rule, 1024, "rule")
        _require_text(proposal.assumptions, 512, "assumptions", optional=True)
        _require_text(proposal.scope, 256, "scope")
        key = f"proposal_{index}"
        column = _column(proposal, domains)
        columns[key] = column
        addition = proposal.model_dump(exclude={"forecasts"})
        addition.update(key=key, reserve=False, predictions={} if initial else column)
        if view["actionKind"] == "refine":
            if not any(c.get("key") == view["target"] for c in view["candidates"]):
                raise ToolInputError("Missing refinement target")
            addition["parent"] = view["target"]
        additions.append(addition)
    checks = (
        [
            {
                **{k: q[k] for k in ("id", "question", "group", "outcomes")},
                "channel": "evidence",
                "predictions": {key: column[q["id"]] for key, column in columns.items()},
            }
            for q in rows
        ]
        if initial
        else []
    )
    return _result(view, reason, "candidates", candidates=additions, checks=checks)
