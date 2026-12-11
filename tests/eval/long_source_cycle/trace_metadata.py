"""Checkpoint evidence from content-free OTLP metadata and exact pinned aliases.

The installed adapter exports operation.kind/model.alias, but not model.phase.
Phase token totals come from native Runtime diagnostics, never inferred text.
"""


def attributes(span):
    result = {}
    for item in span.get("attributes", []):
        value = item["value"]
        for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
            if key in value:
                result[item["key"]] = value[key]
                break
    return result


def metadata(spans, *, main_aliases, compactor_aliases, submission_tools):
    checkpoints, models, submissions, unknown = [], [], [], set()
    for span in spans:
        attr = attributes(span)
        start, end = int(span["startTimeUnixNano"]), int(span["endTimeUnixNano"])
        if end < start:
            raise ValueError("Invalid span interval")
        succeeded = attr.get("outcome") == "succeeded"
        if attr.get("operation.kind") == "context_compaction":
            checkpoints.append({"start": start, "end": end, "outcome": attr.get("outcome")})
        if span["name"] == "contractor.worker.model":
            alias = attr.get("model.alias")
            if alias not in set(main_aliases) | set(compactor_aliases):
                unknown.add(alias)
            models.append({"start": start, "end": end, "alias": alias, "succeeded": succeeded})
        if span["name"] == "contractor.worker.tool" and attr.get("tool.name") in submission_tools and succeeded:
            submissions.append(start)
    compactor_calls = [
        model for model in models
        if model["alias"] in compactor_aliases
        and any(c["start"] <= model["start"] <= model["end"] <= c["end"] for c in checkpoints)
    ]
    committed = [c for c in checkpoints if c["outcome"] == "succeeded"]
    accepted_start = max(submissions) if submissions else None
    return {
        "checkpoints": sorted(checkpoints, key=lambda c: c["start"]),
        "committedCheckpoints": len(committed),
        "compactorModelCalls": len(compactor_calls),
        "compactorAliases": sorted({c["alias"] for c in compactor_calls}),
        "unknownModelAliases": sorted(unknown, key=str),
        "acceptedSubmissionStart": accepted_start,
        "committedBeforeSubmission": sum(c["end"] <= accepted_start for c in committed) if accepted_start is not None else 0,
        "phaseAttribution": "Native phase totals plus exact pinned alias within context_compaction interval; adapter does not export model.phase.",
    }
