from __future__ import annotations

from pathlib import Path

import pytest

from contractor_runtime.settings import parse_settings


def test_settings_use_environment_and_cli_override(tmp_path: Path) -> None:
    files = settings_files(tmp_path)
    environment = {
        "CONTRACTOR_CONTROL_PLANE_URL": "https://control.example:8443",
        "CONTRACTOR_ADVERTISED_CONTROL_URL": "https://agent.example:9443",
        "CONTRACTOR_ADVERTISED_A2A_URL": "https://agent.example:9444",
        "CONTRACTOR_CA_FILE": str(files[0]),
        "CONTRACTOR_CERTIFICATE_FILE": str(files[1]),
        "CONTRACTOR_PRIVATE_KEY_FILE": str(files[2]),
        "CONTRACTOR_RUNTIME_LISTEN": "127.0.0.1:9000",
        "CONTRACTOR_WORK_ROOT": str(tmp_path / "work"),
        "CONTRACTOR_RUNTIME_ADAPTERS": "otlp-http@1,http-proxy@1",
    }
    settings = parse_settings(
        [
            "--listen",
            "127.0.0.1:9001",
            "--log-level",
            "debug",
            "--runtime-adapter",
            "otlp-http@1",
        ],
        environment,
    )
    assert (settings.host, settings.port) == ("127.0.0.1", 9001)
    assert settings.log_level == "debug"
    assert settings.control_plane_url == "https://control.example:8443"
    assert settings.enabled_runtime_adapters == ("otlp-http@1",)
    assert str(files[2]) not in repr(settings)


def test_placement_labels_environment_and_cli_override(tmp_path: Path) -> None:
    args = base_arguments(tmp_path)
    settings = parse_settings(args, {"CONTRACTOR_PLACEMENT_LABELS": "cloud/aws,cloud"})
    assert settings.placement_labels == ("cloud", "cloud/aws")
    settings = parse_settings(
        [*args, "--placement-label", "local/lab"],
        {"CONTRACTOR_PLACEMENT_LABELS": "cloud/aws"},
    )
    assert settings.placement_labels == ("local/lab",)
    assert parse_settings(args, {}).placement_labels == ()


@pytest.mark.parametrize(
    "labels",
    ["cloud/*", "region/eu", "cloud/aws,local/lab", "cloud/aws,cloud/hetzner", "cloud,cloud"],
)
def test_invalid_placement_labels_fail_startup(tmp_path: Path, labels: str) -> None:
    with pytest.raises(SystemExit):
        parse_settings(base_arguments(tmp_path), {"CONTRACTOR_PLACEMENT_LABELS": labels})


def test_runtime_adapter_environment_is_sorted_and_unset_means_all(tmp_path: Path) -> None:
    configured = parse_settings(
        base_arguments(tmp_path),
        {"CONTRACTOR_RUNTIME_ADAPTERS": "otlp-http@1,http-proxy@1"},
    )
    defaulted = parse_settings(base_arguments(tmp_path), {})
    assert configured.enabled_runtime_adapters == ("http-proxy@1", "otlp-http@1")
    assert defaulted.enabled_runtime_adapters is None


def test_caido_runtime_adapter_can_be_selected_explicitly(tmp_path: Path) -> None:
    settings = parse_settings(
        [*base_arguments(tmp_path), "--runtime-adapter", "caido-graphql@1"],
        {},
    )
    assert settings.enabled_runtime_adapters == ("caido-graphql@1",)


@pytest.mark.parametrize(
    "value",
    ["", "unknown@1", "otlp-http@1,otlp-http@1", "otlp-http@1,"],
)
def test_invalid_runtime_adapter_allowlist_is_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit):
        parse_settings(
            base_arguments(tmp_path),
            {"CONTRACTOR_RUNTIME_ADAPTERS": value},
        )


def test_allowed_target_networks_use_environment_and_cli_override(tmp_path: Path) -> None:
    defaulted = parse_settings(base_arguments(tmp_path), {})
    assert defaulted.allowed_target_networks == ()
    configured = parse_settings(
        base_arguments(tmp_path),
        {"CONTRACTOR_ALLOWED_TARGET_NETWORKS": "127.0.0.0/8,::1/128"},
    )
    assert [str(value) for value in configured.allowed_target_networks] == [
        "127.0.0.0/8",
        "::1/128",
    ]
    overridden = parse_settings(
        [*base_arguments(tmp_path), "--allowed-target-network", "10.20.0.0/16"],
        {"CONTRACTOR_ALLOWED_TARGET_NETWORKS": "127.0.0.0/8"},
    )
    assert [str(value) for value in overridden.allowed_target_networks] == ["10.20.0.0/16"]


@pytest.mark.parametrize("value", ["localhost", "10.0.0.1/8", "10.0.0.0/33", "10.0.0.0/8,"])
def test_invalid_allowed_target_networks_are_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit):
        parse_settings(base_arguments(tmp_path), {"CONTRACTOR_ALLOWED_TARGET_NETWORKS": value})


def test_removed_initial_label_argument_is_rejected(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit) as error:
        parse_settings([*base_arguments(tmp_path), "--initial-label", "debug"], {})
    assert error.value.code == 2
    assert "unrecognized arguments: --initial-label debug" in capsys.readouterr().err


def test_required_private_settings_are_enforced() -> None:
    with pytest.raises(SystemExit):
        parse_settings([], {})


@pytest.mark.parametrize("listen", ["[::1]:9443", "::1:9443"])
def test_ipv6_listen_uses_unbracketed_socket_host(tmp_path: Path, listen: str) -> None:
    settings = parse_settings([*base_arguments(tmp_path), "--listen", listen], {})
    assert (settings.host, settings.port) == ("::1", 9443)


@pytest.mark.parametrize(
    "listen",
    ["", "localhost", ":9000", "localhost:not-a-port", "x:70000", "[bad]:9443", "[::1:9443"],
)
def test_invalid_listen_is_rejected(tmp_path: Path, listen: str) -> None:
    with pytest.raises(SystemExit):
        parse_settings([*base_arguments(tmp_path), "--listen", listen], {})


@pytest.mark.parametrize(
    "option,value",
    [
        ("--control-plane-url", "http://control.example"),
        ("--control-plane-url", "https://user:secret@control.example"),
        ("--advertised-control-url", "https://agent.example/path?query=yes"),
        ("--advertised-a2a-url", "not-a-url"),
    ],
)
def test_private_urls_must_be_credential_free_https(
    tmp_path: Path, option: str, value: str
) -> None:
    arguments = base_arguments(tmp_path)
    index = arguments.index(option)
    arguments[index + 1] = value
    with pytest.raises(SystemExit):
        parse_settings(arguments, {})


def test_private_key_permissions_are_strict(tmp_path: Path) -> None:
    arguments = base_arguments(tmp_path)
    key = Path(arguments[arguments.index("--private-key-file") + 1])
    key.chmod(0o644)
    with pytest.raises(SystemExit):
        parse_settings(arguments, {})


def test_certificate_expiry_warning_window_can_be_configured(tmp_path: Path) -> None:
    settings = parse_settings(
        base_arguments(tmp_path), {"CONTRACTOR_CERT_EXPIRY_WARNING_DAYS": "14"}
    )
    assert settings.certificate_expiry_warning_days == 14
    settings = parse_settings(
        [*base_arguments(tmp_path), "--cert-expiry-warning-days", "7"],
        {"CONTRACTOR_CERT_EXPIRY_WARNING_DAYS": "14"},
    )
    assert settings.certificate_expiry_warning_days == 7
    with pytest.raises(SystemExit):
        parse_settings([*base_arguments(tmp_path), "--cert-expiry-warning-days", "0"], {})


def base_arguments(tmp_path: Path) -> list[str]:
    ca, certificate, key = settings_files(tmp_path)
    return [
        "--control-plane-url",
        "https://localhost:8443",
        "--advertised-control-url",
        "https://localhost:9443",
        "--advertised-a2a-url",
        "https://localhost:9444",
        "--ca-file",
        str(ca),
        "--certificate-file",
        str(certificate),
        "--private-key-file",
        str(key),
        "--work-root",
        str(tmp_path / "work"),
    ]


def settings_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    paths = (tmp_path / "ca.crt", tmp_path / "agent.crt", tmp_path / "agent.key")
    for path in paths:
        if not path.exists():
            path.write_text("test", encoding="utf-8")
    paths[2].chmod(0o600)
    return paths


@pytest.mark.parametrize("slots", [2, 3, 4, 8])
def test_vpn_rejects_multiple_slots_before_reading_private_config(tmp_path, slots, capsys):
    with pytest.raises(SystemExit):
        parse_settings(
            [
                *base_arguments(tmp_path),
                "--http-vpn-config",
                "/not/read.json",
                "--allocation-slots",
                str(slots),
            ],
            {},
        )
    assert "requires --allocation-slots 1" in capsys.readouterr().err


def test_vpn_settings_require_one_slot_even_for_programmatic_callers(tmp_path):
    from dataclasses import replace

    settings = parse_settings(base_arguments(tmp_path), {})
    assert settings.allocation_slots == 4
    with pytest.raises(ValueError, match="requires --allocation-slots 1"):
        replace(settings, http_vpn_config=tmp_path / "sealed.json")
    assert replace(settings, http_vpn_config=tmp_path / "sealed.json", allocation_slots=1)


def test_eight_slot_ceiling_is_opt_in(tmp_path):
    base = base_arguments(tmp_path)
    assert parse_settings(base, {}).allocation_slots == 4
    assert parse_settings([*base, "--allocation-slots", "8"], {}).allocation_slots == 8
    with pytest.raises(SystemExit):
        parse_settings([*base, "--allocation-slots", "9"], {})
