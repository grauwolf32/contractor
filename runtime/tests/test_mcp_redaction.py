from __future__ import annotations

import json
from pathlib import Path

import pytest
from fakes.spec import allocation_spec

from contractor_runtime.contracts.allocation import AllocationSpec
from contractor_runtime.contracts.codec import PrivateProtocolDecodeError, decode_private
from contractor_runtime.contracts.settings import MCPSettings, RuntimeSettings
from contractor_runtime.redaction import (
    redact_private_values,
    runtime_secrets,
    runtime_setting_values,
)


def fixture():
    return json.loads(
        (
            Path(__file__).parents[2]
            / "api"
            / "testdata"
            / "mcp-gateway"
            / "private-settings-and-redaction-cases.json"
        ).read_text()
    )


def validators():
    from urllib.parse import urljoin

    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    directory = Path(__file__).parents[2] / "api" / "v1alpha1"
    schema = json.loads((directory / "allocation.schema.json").read_text())
    base = schema.get("$id", "https://contractor.invalid/v1alpha1/allocation.schema.json")
    resources = []
    for path in directory.glob("*.schema.json"):
        value = json.loads(path.read_text())
        resource = Resource.from_contents(value, default_specification=DRAFT202012)
        resources.append((urljoin(base, path.name), resource))
        if "$id" in value:
            resources.append((value["$id"], resource))
    registry = Registry().with_resources(resources)
    selected = Draft202012Validator({"$ref": base + "#/$defs/MCPSettings"}, registry=registry)
    allocation = Draft202012Validator(schema, registry=registry)
    return selected, allocation


def test_shared_mcp_private_settings_and_safe_errors():
    data = fixture()
    selected_validator, _ = validators()
    for case in data["settings"]:
        assert selected_validator.is_valid(case["value"]) == case.get(
            "schemaValid", case["valid"]
        ), case["name"]
        raw = json.dumps(case["value"])
        if case["valid"]:
            value = decode_private(MCPSettings, raw)
            assert value.model_dump(mode="json", by_alias=True, exclude_none=True) == case["value"]
        else:
            with pytest.raises(PrivateProtocolDecodeError) as caught:
                decode_private(MCPSettings, raw)
            assert data["private"]["token"] not in str(caught.value)


def test_shared_mcp_allocations_require_exact_selected_consumer():
    cases = fixture()
    _, allocation_validator = validators()
    for case in cases["allocations"]:
        value = allocation_spec().model_dump(mode="json", by_alias=True, exclude_none=True)
        if case["selected"]:
            value["agentTemplate"]["toolsets"] = [
                {"ref": {"toolsetId": "mcp", "version": "1"}, "tools": ["docs-lookup"]}
            ]
        if case["settings"]:
            value["runtimeSettings"]["mcp"] = cases["private"]
        value["resolvedRuntimeConfigProvenance"]["runtimeCredentialRefs"] = [
            {"credentialId": "docs-key" + str(i), "kind": "mcp-gateway-key@1"}
            for i in range(case["credentialRefs"])
        ]
        assert allocation_validator.is_valid(value) == case["valid"], case["name"]
        if case["valid"]:
            decode_private(AllocationSpec, json.dumps(value))
        else:
            with pytest.raises(PrivateProtocolDecodeError) as caught:
                decode_private(AllocationSpec, json.dumps(value))
            assert cases["private"]["token"] not in str(caught.value)


def test_shared_mcp_values_feed_every_shared_redaction_boundary():
    data = fixture()["private"]
    value = allocation_spec().runtime_settings.model_dump(
        mode="json", by_alias=True, exclude_none=True
    )
    value["mcp"] = data
    settings = decode_private(RuntimeSettings, json.dumps(value))
    assert data["token"] in runtime_secrets(settings)
    assert data["endpoint"] not in runtime_secrets(settings)
    assert data["endpoint"] in runtime_setting_values(settings)
    assert data["token"] not in repr(settings)
    assert data["token"] not in repr(settings.mcp)
    redacted = redact_private_values(
        "before " + data["token"] + " after", runtime_secrets(settings)
    )
    assert data["token"] not in redacted
