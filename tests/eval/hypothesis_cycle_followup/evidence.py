"""Bounded review projections and received-trace checks for the live Eval caller."""

from collections import Counter
import json


def review_evidence(tasks, hypotheses, findings, policy_digest):
    if len(tasks) > 12 or len(hypotheses) > 8 or len(findings) > 128:
        raise ValueError("review record bound")
    events = []
    for task in sorted(tasks, key=lambda row: row["ordinal"]):
        document = task["document"]
        event = {
            "task": document["task_id"],
            "workflow": document["workflow"],
            "state": task["state"],
            "assignedHypothesis": document.get("hypothesis"),
            "referencePolicyAvailableToCheck": any(
                value["digest"] == policy_digest
                for value in document["inputs"].values()
            ),
            "technicalGap": task.get("gap_code"),
            "selectedEarlierTasks": task.get("source", {}).get(
                "observation_task_ids", []
            ),
            "results": [
                {
                    key: item[key]
                    for key in (
                        "verdict",
                        "rationale",
                        "tested_conditions",
                        "limitations",
                    )
                    if key in item
                }
                for item in task.get("collectedResult", {}).get("items", [])
            ],
        }
        events.append(event)
    result = {
        "policyMeaning": "Reference policy is the review yardstick. Original checks may not have "
        "received it; judge their evidence use only against their available materials.",
        "assertions": [
            {
                **{
                    key: row["document"][key]
                    for key in ("id", "revision", "statement", "scope", "grounds")
                },
                "producerRun": row["document"]["origin"]["run_id"],
            }
            for row in hypotheses
        ],
        "events": events,
        "findings": [
            {
                key: finding[key]
                for key in (
                    "findingId",
                    "firstReceiptId",
                    "claim",
                    "analystVerdict",
                    "analystSeverity",
                    "duplicateTargetId",
                )
                if key in finding
            }
            for finding in findings
        ],
    }
    for finding, projected in zip(findings, result["findings"], strict=True):
        if "collectedSources" in finding:
            projected["collectedSources"] = [
                {
                    "receiptId": source["receiptId"],
                    "proposalDigest": source["proposal"]["digest"],
                    "runId": source["origin"]["runId"],
                    **{
                        key: value
                        for key, value in source["origin"].get("audit", {}).items()
                        if key in {"taskId", "hypothesis"}
                    },
                }
                for source in finding["collectedSources"]
            ]
    if len(json.dumps(result, ensure_ascii=False).encode()) > 256 * 1024:
        raise ValueError("review evidence byte bound")
    return result


def trace_coverage(run, spans):
    """Use deduplicated received spans plus complete native Worker diagnostics."""
    if len(spans) > 4096 or len(run["attempts"]) > 32:
        raise ValueError("trace inventory bound")
    unique = {}
    for span in spans:
        key = (span["traceId"], span["spanId"])
        if key in unique and unique[key] != span:
            raise ValueError("conflicting trace identity")
        unique[key] = span
    counts = Counter(span["name"] for span in unique.values())
    models, tools, dropped, native_complete = 0, 0, 0, bool(run["attempts"])
    for attempt in run["attempts"]:
        metrics = attempt["metrics"]
        models += metrics["modelCalls"]
        native_complete &= metrics["reportsComplete"] and not metrics["truncated"]
        for calls in attempt["toolCallsByAgent"].values():
            tools += len(calls["items"])
            native_complete &= calls.get("complete", False) and not calls.get(
                "detailTruncated", True
            )
        diagnostics = attempt.get("collectedRuntimeDiagnostics", [])
        native_complete &= len(diagnostics) == len(attempt["toolCallsByAgent"])
        for diagnostic in diagnostics:
            native_complete &= diagnostic["status"] == "available" and diagnostic.get(
                "complete", False
            )
            exporters = [a for a in diagnostic["adapters"] if a["ref"] == "otlp-http@1"]
            native_complete &= len(exporters) == 1
            for exporter in exporters:
                dropped += sum(
                    int(n) for n in exporter.get("droppedSpans", {}).values()
                )
                native_complete &= exporter.get("flushSucceeded", False)
    received = [counts["contractor.worker.model"], counts["contractor.worker.tool"]]
    return {
        "nativeModelCalls": models,
        "nativeWorkerToolCalls": tools,
        "receivedModelSpans": received[0],
        "receivedWorkerToolSpans": received[1],
        "droppedSpans": dropped,
        "nativeComplete": bool(native_complete),
        "complete": bool(unique)
        and bool(native_complete)
        and dropped == 0
        and received == [models, tools],
    }
