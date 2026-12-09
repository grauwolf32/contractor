from __future__ import annotations

import time

import pytest
import yaml

from contractor_runtime.toolsets.scan.nuclei_http import (
    execution_package,
    selection_package,
    source_selection,
)
from contractor_runtime.toolsets.scan.nuclei_package import PackageError, snapshot_package
from contractor_runtime.toolsets.scan.nuclei_rulepack import materialize_rulepack

TEMPLATE = """id: fixture
info: {name: Fixture, author: contractor, severity: info}
variables: {unused: "{{forbidden_lookup()}}"}
http:
- method: GET
  path: ["{{BaseURL}}"]
  matchers: [{type: status, status: [200]}]
"""
HELPER = """name: Non-template helper
on: [push]
settings: &shared {VALUE: fixture}
jobs:
  check:
    id: nested-step-id
    settings: *shared
"""


@pytest.mark.parametrize("name", [".github/workflows/ci.yml", "helpers/settings.yaml"])
def test_metadata_skips_non_template_helpers_but_preserves_their_package_bytes(tmp_path, name):
    source = tmp_path / "source"
    source.mkdir()
    (source / "template.yaml").write_text(TEMPLATE)
    helper = source / name
    helper.parent.mkdir(parents=True)
    helper.write_text(HELPER)
    first = snapshot_package(source, tmp_path / "first", time.monotonic() + 10)
    metadata = selection_package(first, tmp_path / "metadata", time.monotonic() + 10)
    assert [path.relative_to(metadata).as_posix() for path in metadata.rglob("*.yaml")] == [
        "template.yaml"
    ]
    projected = yaml.safe_load((metadata / "template.yaml").read_bytes())
    assert projected["id"] == "fixture"
    assert set(projected) == {"id", "info", "http"}
    assert "forbidden_lookup" not in (metadata / "template.yaml").read_text()
    assert (first.root / name).read_text() == HELPER
    assert {record["path"] for record in first.files} == {"template.yaml", name}
    helper.write_text(HELPER + "# changed helper bytes\n")
    second = snapshot_package(source, tmp_path / "second", time.monotonic() + 10)
    assert first.digest != second.digest
    assert (first.root / "template.yaml").read_text() == TEMPLATE


@pytest.mark.parametrize(
    "template",
    [
        TEMPLATE,
        TEMPLATE.replace("id: fixture", "'id': fixture"),
        TEMPLATE.replace("Fixture, author", "泛微 Fixture, author"),
        "\n".join("  " + line for line in TEMPLATE.splitlines()) + "\n",
        '{"id":"fixture","info":{"name":"Fixture","author":"contractor",'
        '"severity":"info"},"http":[{"method":"GET","path":["{{BaseURL}}"]}]}',
    ],
)
def test_metadata_identity_uses_root_mapping_keys_for_all_existing_yaml_forms(tmp_path, template):
    source = tmp_path / "source"
    source.mkdir()
    (source / "template.yaml").write_text(template)
    snapshot = snapshot_package(source, tmp_path / "snapshot", time.monotonic() + 10)
    metadata = selection_package(snapshot, tmp_path / "metadata", time.monotonic() + 10)
    assert yaml.safe_load((metadata / "template.yaml").read_bytes())["id"] == "fixture"


@pytest.mark.parametrize(
    "template",
    [
        TEMPLATE.replace("id: fixture", "id: true"),
        TEMPLATE.replace("id: fixture", "id: fixture\nid: duplicate"),
        TEMPLATE.replace("author: contractor", "author: &metadata contractor, copy: *metadata"),
    ],
)
def test_malformed_template_candidates_still_fail_strictly(tmp_path, template):
    source = tmp_path / "source"
    source.mkdir()
    (source / "template.yaml").write_text(template)
    snapshot = snapshot_package(source, tmp_path / "snapshot", time.monotonic() + 10)
    with pytest.raises(PackageError, match=r"^nuclei_selection_invalid$"):
        selection_package(snapshot, tmp_path / "metadata", time.monotonic() + 10)


def test_helper_classification_never_relaxes_selected_or_custom_rule_parsing(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "helper.yaml").write_text(HELPER)
    snapshot = snapshot_package(source, tmp_path / "snapshot", time.monotonic() + 10)
    with pytest.raises(PackageError, match=r"^nuclei_selection_invalid$"):
        execution_package(
            snapshot, ["helper.yaml"], tmp_path / "execution", time.monotonic() + 10, None
        )
    with pytest.raises(PackageError, match=r"^nuclei_rulepack_invalid$"):
        materialize_rulepack(
            HELPER.encode(), "application/yaml", tmp_path / "custom", time.monotonic() + 10
        )


def test_large_unselected_request_body_does_not_consume_metadata_parser_budget(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    large = TEMPLATE + "  body: |\n    " + "x" * (2 * 1024 * 1024) + "\n"
    (source / "large.yaml").write_text(large)
    snapshot = snapshot_package(source, tmp_path / "snapshot", time.monotonic() + 10)
    metadata = selection_package(snapshot, tmp_path / "metadata", time.monotonic() + 10)
    assert yaml.safe_load((metadata / "large.yaml").read_bytes())["id"] == "fixture"
    assert (snapshot.root / "large.yaml").read_text() == large
    with pytest.raises(PackageError, match=r"^nuclei_selection_invalid$"):
        execution_package(
            snapshot, ["large.yaml"], tmp_path / "execution", time.monotonic() + 10, None
        )


def test_unsupported_original_body_is_rejected_if_selected(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    original = TEMPLATE + "copy: &metadata value\nother: *metadata\n"
    (source / "rule.yaml").write_text(original)
    snapshot = snapshot_package(source, tmp_path / "snapshot", time.monotonic() + 10)
    metadata = selection_package(snapshot, tmp_path / "metadata", time.monotonic() + 10)
    assert "copy" not in yaml.safe_load((metadata / "rule.yaml").read_bytes())
    with pytest.raises(PackageError, match=r"^nuclei_selection_invalid$"):
        execution_package(
            snapshot, ["rule.yaml"], tmp_path / "execution", time.monotonic() + 10, None
        )


@pytest.mark.parametrize(
    "banner",
    [
        "",
        "Listing available  nuclei templates for /installed\n",
        "Listing available v10.5.2 nuclei templates for /installed\n",
    ],
)
def test_native_selection_banner_maps_to_the_same_exact_source_manifest(tmp_path, banner):
    import json

    from contractor_runtime.toolsets.scan.nuclei_package import selected_manifest

    source = tmp_path / "source"
    source.mkdir()
    (source / "template.yaml").write_text(TEMPLATE)
    snapshot = snapshot_package(source, tmp_path / "snapshot", time.monotonic() + 10)
    metadata = selection_package(snapshot, tmp_path / "metadata", time.monotonic() + 10)
    original, paths = source_selection(
        snapshot,
        metadata,
        (banner + str(metadata / "template.yaml") + "\n").encode(),
        time.monotonic() + 10,
    )
    manifest, count = selected_manifest(snapshot, original, "v3.11.1", time.monotonic() + 10)
    assert paths == ["template.yaml"] and count == 1
    assert json.loads(manifest)["packageDigest"] == snapshot.digest
    # Uncontrolled native selection uses the same banner grammar.
    _, count = selected_manifest(
        snapshot,
        (banner + str(snapshot.root / "template.yaml") + "\n").encode(),
        "v3.11.1",
        time.monotonic() + 10,
    )
    assert count == 1
    for invalid in [
        "Listing available unknown nuclei templates for /installed\n",
        "template.yaml\n" + "Listing available v10.5.2 nuclei templates for /installed\n",
    ]:
        with pytest.raises(PackageError, match=r"^nuclei_selection_invalid$"):
            source_selection(snapshot, metadata, invalid.encode(), time.monotonic() + 10)
