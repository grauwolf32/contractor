"""Read the same compact JSON a Runtime operator sees."""

import json

from contractor_runtime.log import JsonFormatter


def rejections(caplog):
    return [
        json.loads(JsonFormatter().format(record))
        for record in caplog.records
        if getattr(record, "phase", "").endswith("_admission")
    ]


def assert_local_rejection(caplog, phase):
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
