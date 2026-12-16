"""Small, invocation-local result cards. The model supplies only the answer."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field

from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.core.tool_metrics import elapsed_ms
from contractor_runtime.shared_config import get_shared_config

_MAX_CALLS = 16


@dataclass(slots=True)
class AssistantTrace:
    enabled: bool = False
    calls: list[dict] = field(default_factory=list)
    omitted: bool = False

    def reset(self) -> None:
        self.calls.clear()
        self.omitted = False

    @contextmanager
    def capture(self, name: str) -> Iterator[dict]:
        # Reserve the slot before awaiting I/O to retain invocation order.
        entry = {"tool": name}
        if not self.enabled:
            yield entry
            return
        if len(self.calls) >= _MAX_CALLS:
            self.omitted = True
            raise ToolInputError("Tool limit reached. Finish using the available data.")
        self.calls.append(entry)
        start = time.perf_counter_ns()
        try:
            yield entry
        finally:
            entry["durationMs"] = elapsed_ms(start)

    def wrap(self, answer: str) -> str | None:
        # Keep the original answer intact. Never truncate JSON or accept
        # model-authored JSON in place of Runtime-owned fields.
        calls = deepcopy(self.calls)
        omitted = self.omitted
        while True:
            text = json.dumps(
                {"answer": answer, "calls": calls, "omitted": omitted},
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            if len(text.encode()) <= get_shared_config().worker_result_max_bytes:
                return text
            if not calls:
                return None
            # Keep the decision card usable when large input lists compete
            # for reply space. Only reduce the saved preview, never model input.
            directories = [
                c["view"]
                for c in calls
                if c["tool"]
                in {
                    "compare_review_projects",
                    "list_review_findings",
                    "list_review_facts",
                    "list_review_hypotheses",
                }
                and "view" in c
                and c["view"]["rows"]
            ]
            if directories:
                largest = max(directories, key=lambda v: len(v["rows"]))
                largest["rows"] = largest["rows"][: len(largest["rows"]) // 2]
                largest["more"] = True
                omitted = True
                continue
            calls.pop()
            omitted = True
