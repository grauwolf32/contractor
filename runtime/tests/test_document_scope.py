import json

import pytest

from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.common.document_scope import DocumentScope, validate_pass_notes

SOURCE = ArtifactRef(namespace="inputs", name="source", revision="s1")
DOC = ArtifactRef(namespace="first", name="openapi", revision="d1")


def record(**changes):
    data = dict(
        source=SOURCE.model_dump(),
        document=DOC.model_dump(),
        baseline=None,
        scope="groups",
        openGroups=["billing", "shipping"],
        resolutions=[],
        decision="continue",
        reasons=["initial", "groups"],
        reviewed="catalog",
        remaining="",
        metrics={"operations": 3},
    )
    return json.dumps(data | changes).encode()


@pytest.mark.parametrize(
    "data",
    [
        record(source=SOURCE.model_dump() | {"revision": "s2"}),
        record(document=DOC.model_dump() | {"revision": "d2"}),
        record(scope="reminder"),
        record(openGroups=[]),
        record(extra="unexpected"),
        record() + b" " * 32768,
        b'{"scope":"groups","scope":"groups"}',
        record(decision="stop"),
    ],
)
def test_pass_rejects_unrelated_or_invalid_scope(data):
    with pytest.raises(ValueError):
        DocumentScope.from_record("groups", SOURCE, DOC, data)


def test_pass_rejects_contradictory_saved_groups():
    closed = {"group": "orders", "outcome": "checked", "reason": "Covered by schema"}
    valid = record(resolutions=[closed])
    prior = DocumentScope.from_record("groups", SOURCE, DOC, valid)
    assert prior.projection()["previousPass"]["openGroups"] == ["billing", "shipping"]
    for invalid in (
        record(resolutions=[closed, closed | {"group": " orders ", "outcome": "excluded"}]),
        record(resolutions=[closed | {"group": " billing "}]),
        record(reasons=["initial", "groups", "groups"]),
    ):
        with pytest.raises(ValueError):
            DocumentScope.from_record("groups", SOURCE, DOC, invalid)


def test_pass_needs_explicit_resolution_even_on_quiet_review():
    old = DocumentScope.from_record("groups", SOURCE, DOC, record())
    assert old.reconcile(([], []))["openGroups"] == ["billing", "shipping"]
    assert old.projection() == {
        "previousPass": {
            "reviewed": "catalog",
            "remaining": "",
            "openGroups": ["billing", "shipping"],
        }
    }
    reason = {"group": "shipping", "outcome": "excluded", "reason": "Outside the selected package"}
    done = {"group": "billing", "outcome": "checked", "reason": "Already represented by invoice"}
    assert old.reconcile(([], [reason]))["openGroups"] == ["billing"]
    assert old.reconcile(([], [done, reason]))["openGroups"] == []
    for bad in (
        [reason, reason],
        [reason | {"group": "typo"}],
        [reason | {"reason": " "}],
        [reason | {"outcome": "guess"}],
    ):
        with pytest.raises(ToolInputError):
            old.reconcile(([], bad))
    assert old.reconcile(([], []))["openGroups"] == ["billing", "shipping"]


def test_pass_rejects_overflow_without_losing_groups():
    names = [f"module{i}" for i in range(32)]
    old = DocumentScope.from_record("groups", SOURCE, DOC, record(openGroups=names))
    assert old.reconcile((names, []))["openGroups"] == names
    with pytest.raises(ToolInputError):
        old.reconcile((["more"], []))
    assert old.reconcile(([], []))["openGroups"] == names


def test_finish_both_invalid_notes_report_lengths_without_echoing_text():
    with pytest.raises(ToolInputError) as caught:
        validate_pass_notes("sensitive" + "x" * 510, "y" * 663)
    message = str(caught.value)
    assert "reviewed has 519 characters (max 512)" in message
    assert "remaining has 663 characters (max 512)" in message
    assert "sensitive" not in message and len(message.encode()) < 512
    with pytest.raises(ToolInputError, match="reviewed must name"):
        validate_pass_notes("  ", "")
    with pytest.raises(ToolInputError, match="remaining must be a string"):
        validate_pass_notes("ok", None)


def test_group_repair_identifies_safe_fields_without_leaking_arguments():
    old = DocumentScope.from_record("groups", SOURCE, DOC, record())
    ok = {"group": "billing", "outcome": "checked", "reason": "invoice checked"}
    for names, items, path in [
        (["ok", " "], [], "opened[1]"),
        (["a"] * 33, [], "opened"),
        ([], [ok] * 33, "resolved"),
        ([], [ok, ok], "resolved[1].group"),
        ([], [ok | {"group": "private-value"}], "resolved[0].group"),
        ([], [ok | {"private-value": 1}], "resolved[0]"),
        ([], [ok | {"reason": "x" * 161}], "resolved[0].reason"),
        ([], [{"group": "billing", "outcome": "checked"}], "resolved[0].reason"),
        (["billing"], [ok], "opened[0]"),
    ]:
        with pytest.raises(ToolInputError) as caught:
            old.reconcile((names, items))
        assert path in str(caught.value)
        assert "private-value" not in str(caught.value)
    assert old.reconcile(([], []))["openGroups"] == ["billing", "shipping"]
