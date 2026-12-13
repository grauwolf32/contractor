"""The protobuf projection uses the same domain rules as the strict JSON boundary."""

import json

import pytest
from test_contracts import FIXTURES, INVALID_MODELS, VALID_MODELS

from contractor_runtime.contracts import PrivateProtocolDecodeError, decode_private
from contractor_runtime.contracts.codec import decode_private_projection
from contractor_runtime.strict_json import strict_json_loads


@pytest.mark.parametrize(("filename", "model"), [*VALID_MODELS.items(), *INVALID_MODELS.items()])
def test_shared_private_projection_matches_json_fixtures(filename, model):
    directory = "valid" if filename in VALID_MODELS else "invalid"
    raw = (FIXTURES / directory / filename).read_bytes()
    try:
        value = strict_json_loads(raw)
    except ValueError:
        # Duplicate keys have no dictionary representation; the raw boundary
        # must still reject them before any projection is constructed.
        with pytest.raises(PrivateProtocolDecodeError):
            decode_private(model, raw)
        return
    try:
        expected = decode_private(model, raw)
    except PrivateProtocolDecodeError as failure:
        with pytest.raises(PrivateProtocolDecodeError) as projected:
            decode_private_projection(model, value)
        try:
            json.dumps(value, allow_nan=False)
        except ValueError:
            # A raw JSON exponent may overflow a Python float. Protobuf finite
            # number/projection checks reject that value before domain validation.
            assert projected.value.reason == "schema"
        else:
            assert projected.value.reason == failure.reason
    else:
        assert decode_private_projection(model, value) == expected


def test_private_projection_does_not_rescan_generated_json(monkeypatch):
    import contractor_runtime.contracts.codec as private_codec
    from contractor_runtime.contracts import ReleaseAllocationRequest

    scans = []
    original = private_codec.strict_json_loads

    def scan(raw):
        scans.append(raw)
        return original(raw)

    monkeypatch.setattr(private_codec, "strict_json_loads", scan)
    value = {"apiVersion": "contractor/v1alpha1", "allocationId": "allocation-test"}
    decode_private_projection(ReleaseAllocationRequest, value)
    assert not scans
    decode_private(ReleaseAllocationRequest, json.dumps(value))
    assert len(scans) == 1
