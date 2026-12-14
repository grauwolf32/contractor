"""Publish bounded text-edit forecasts without selecting or observing a probe."""

import sys
from pathlib import Path

from field import parse_forecasts, store_once


def build(args):
    names, checks = parse_forecasts(args)
    if not any(len(set(q.predictions)) > 1 for q in checks):
        raise ValueError("predict at least one difference")
    return {
        "schema": "contractor.research.proposals.v1",
        "hypotheses": list(names),
        "observations": [],
        "checks": [{"id": q.name, "predictions": list(q.predictions)} for q in checks],
    }


if __name__ == "__main__":
    try:
        store_once(Path("report.json"), build(sys.argv[1:]))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
    print("READY")
