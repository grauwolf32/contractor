import json

import pytest

from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.common.document_scope import DocumentScope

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
