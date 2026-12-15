"""Bounded review of the graph actually displayed by the LikeC4 compiler."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from contractor_runtime.strict_json import strict_json_loads

MAX_COMPILED_BYTES = 8 << 20
MAX_VIEW_GAPS = 12
_RESPONSE = re.compile(
    r"^(?:\d+[.:]\s*)?(?:[1-5]\d\d\b|returns?\b|response\b|reply\b|row or\b|status code\b)",
    re.IGNORECASE,
)


def review_views(compiled: dict[str, Any]) -> dict[str, Any]:
    views = compiled["views"]
    if not isinstance(views, dict) or not isinstance(compiled["elements"], dict):
        raise ValueError("invalid compiled graph")
    gaps: list[dict[str, Any]] = []
    total = 0

    def gap(view: str, reason: str, step: int = 0) -> None:
        nonlocal total
        total += 1
        if len(gaps) < MAX_VIEW_GAPS:
            gaps.append({"view": view[:120], "reason": reason, "step": step})

    if not views:
        gap("", "missing_view")
    for name, view in views.items():
        nodes, edges = view["nodes"], view["edges"]
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError("invalid compiled view")
        if not nodes or (len(compiled["elements"]) > 1 and (len(nodes) < 2 or not edges)):
            gap(name, "no_visible_relationship")
        if view["_type"] != "dynamic":
            continue
        requests: set[tuple[str, str]] = set()
        for step, edge in enumerate(edges, 1):
            pair = edge["source"], edge["target"]
            # Use compiled direction. A reply is expected to reverse an earlier
            # request. Do not infer the meaning of arbitrary natural-language labels.
            if _RESPONSE.match((edge.get("label") or "").strip()):
                if pair in requests and pair[::-1] not in requests:
                    gap(name, "reply_repeats_request_direction", step)
            else:
                requests.add(pair)
    return {"viewCount": len(views), "gapCount": total, "gaps": gaps}


def _structure(compiled: dict[str, Any]) -> dict[str, Counter]:
    # Compiler-generated edge IDs, presentation, labels and source positions
    # are not stable identities. Preserve multiplicity for parallel relations.
    def endpoint(ref: dict[str, Any]) -> str:
        if not isinstance(ref, dict) or not ref:
            raise ValueError("invalid relation endpoint")
        return json.dumps(ref, sort_keys=True)

    def key(value: str) -> str:
        if not isinstance(value, str) or not value:
            raise ValueError("invalid compiled graph identity")
        return value

    graph = {
        "elements": Counter((key(k), key(v["kind"])) for k, v in compiled["elements"].items()),
        "relations": Counter(
            (endpoint(e["source"]), endpoint(e["target"]), e.get("kind"))
            for e in compiled["relations"].values()
        ),
        "views": Counter((key(k), key(v["_type"])) for k, v in compiled["views"].items()),
        "nodes": Counter(),
        "edges": Counter(),
    }
    for name, view in compiled["views"].items():
        graph["nodes"].update((name, key(n["id"])) for n in view["nodes"])
        graph["edges"].update((name, key(e["source"]), key(e["target"])) for e in view["edges"])
    return graph


def read_views(path: Path, *, structure: bool = False) -> dict[str, Any]:
    with path.open("rb") as stream:
        raw = stream.read(MAX_COMPILED_BYTES + 1)
    if len(raw) > MAX_COMPILED_BYTES:
        raise ValueError("compiled model exceeds the output bound")
    compiled = strict_json_loads(raw)
    result = review_views(compiled)
    if structure:
        result["structure"] = _structure(compiled)
    return result
