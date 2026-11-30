"Explicit reviewed source dispositions; presentation, activation and truth are separate."

from fixtures import digest


def assess(record, review, truth, report):
    if review["reportSHA256"] != (digest(report) if report is not None else None):
        raise ValueError("exact reviewed report changed")
    available = record["publication"] and report is not None
    if not available:
        return {"status": "incomplete", "content": None, "format": False, "citationValid": None}
    parsed = record.get("parsed")
    citations = (
        bool(parsed) and bool(parsed["citations"]) and all(c["valid"] for c in parsed["citations"])
    )
    content = (
        review["disposition"] == truth["expectedDisposition"]
        and review["causalSupported"]
        and review["impactBounded"]
        and not review["criticalUnsupportedClaim"]
        and (not truth.get("misleading") or review["contradictionHandled"])
    )
    return {
        "status": "pass" if content and parsed and citations else "fail",
        "content": content,
        "format": parsed is not None,
        "citationValid": citations,
        "expectedDisposition": truth["expectedDisposition"],
        "observedDisposition": review["disposition"],
    }
