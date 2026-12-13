"""Read the same compact JSON a Runtime operator sees."""

import json

from contractor_runtime.log import JsonFormatter


def rejections(caplog):
    return [
        json.loads(JsonFormatter().format(record))
        for record in caplog.records
        if getattr(record, "phase", "").endswith("_admission")
    ]


def rejected_request_ceiling(caplog, phase):
    """Check the operator's numbers and derive the exact fit for a new attempt."""
    [row] = rejections(caplog)
    assert row["phase"] == phase
    assert row["outcome"] == "rejected"
    assert row["dispatchCount"] == 0
    assert row["capacityRule"] == "context"
    assert row["measurementScope"] == "request"
    assert (
        row["excessBytes"]
        == (
            row["inputBytes"]
            + row["framingTokens"]
            + row["outputReserve"]
            - row["effectiveCeiling"]
        )
        > 0
    )
    assert row["messageCount"] >= 1
    return row["effectiveCeiling"] + row["excessBytes"]
