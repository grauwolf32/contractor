"""The privilege boundary rejects untrusted interpretation before any dial."""

import ipaddress
import json

import pytest

from contractor_runtime.vpn.owner import Config, Network, VPNError, decode, validate_profile

PROFILE = b"""client
dev tun
proto udp
remote vpn.example.test 1194
remote-cert-tls server
<ca>
TEST-CA
</ca>
<cert>
TEST-CERT
</cert>
<key>
TEST-PRIVATE-KEY
</key>
"""


def config():
    return {
        "version": 1,
        "runtimeUid": 999,
        "profile": "/etc/contractor-http-vpn/secrets/lab.ovpn",
        "origins": ["http://machine.htb", "http://10.129.1.2"],
        "addressRanges": ["10.129.1.2/32"],
        "aliases": {"machine.htb": "10.129.1.2"},
    }


def test_profile_is_self_contained_and_owner_supplies_device_and_verbosity():
    result = validate_profile(PROFILE + b"verb 3\nresolv-retry infinite\n")
    assert b"dev tun\n" not in result
    assert b"verb " not in result
    assert b"resolv-retry " not in result
    assert b"TEST-PRIVATE-KEY" in result


@pytest.mark.parametrize(
    "directive",
    [
        b"up /tmp/script",
        b"plugin /tmp/plugin.so",
        b"config /tmp/include",
        b"ca /tmp/ca.crt",
        b"auth-user-pass /tmp/password",
        b"log /tmp/log",
        b"tls-export-cert /tmp/certs",
        b"keylog /tmp/keylog",
        b"route-up /tmp/script",
        b"setenv LD_PRELOAD /tmp/evil.so",
        b"--up /tmp/script",
        b"daemon",
        b"cd /tmp",
        b"http-proxy other.example 8080",
        b"management 127.0.0.1 5555",
        b"dev tap",
        b"remote duplicate.example 443",
        b"auth SHA256\nauth SHA1",
        b'verb "3\nup /tmp/script"',
    ],
)
def test_profile_rejects_executable_file_log_and_duplicate_options(directive):
    with pytest.raises(VPNError) as error:
        validate_profile(PROFILE + directive + b"\n")
    assert "PRIVATE" not in str(error.value)
    assert "/tmp" not in str(error.value)


@pytest.mark.parametrize(
    "data",
    [
        PROFILE.replace(b"</key>", b""),
        PROFILE.replace(b"TEST-PRIVATE-KEY", b"<ca>"),
        PROFILE + b"<key>\nOTHER\n</key>\n",
        PROFILE + b"\x00",
        b"x" * ((1 << 20) + 1),
    ],
)
def test_profile_rejects_malformed_or_excess_material(data):
    with pytest.raises(VPNError):
        validate_profile(data)


def test_config_has_exact_origins_and_ipv4_aliases_within_declared_ranges():
    c = Config(config())
    assert c.ranges == (ipaddress.IPv4Network("10.129.1.2/32"),)
    assert c.aliases == {"machine.htb": "10.129.1.2"}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("aliases", {"machine.htb": "10.129.1.3"}),
        ("aliases", {"machine.htb": "::1"}),
        ("origins", ["http://machine.htb/"]),
        ("origins", ["http://machine.htb?x=1"]),
        ("origins", ["http://user:pass@machine.htb"]),
        ("origins", ["http://other.htb"]),
        ("addressRanges", ["0.0.0.0/0"]),
        ("addressRanges", ["::/0"]),
        ("addressRanges", ["10.129.1.2/32"] * 129),
        ("runtimeUid", True),
    ],
)
def test_config_rejects_ambiguous_authority(key, value):
    data = config()
    data[key] = value
    with pytest.raises(VPNError):
        Config(data)


def test_private_json_rejects_duplicate_members_and_nonfinite_numbers():
    for data in (b'{"version":1,"version":1}', b'{"version":NaN}'):
        with pytest.raises(VPNError):
            decode(data)


def test_source_rule_precedes_main_and_cleanup_keeps_foreign_interface(tmp_path, monkeypatch):
    network = Network("a" * 32, tmp_path)
    assert 0 < network.priority < 32766
    monkeypatch.setattr(
        Network, "links", lambda _: [{"ifname": network.interface, "ifalias": "foreign"}]
    )
    with pytest.raises(VPNError):
        network.close()
    assert not (tmp_path / "record.json").exists()


def test_unknown_config_member_is_not_ignored():
    data = config()
    data["profileCommand"] = "untrusted"
    with pytest.raises(VPNError):
        Config(json.loads(json.dumps(data)))


@pytest.mark.parametrize("address", ["10.77.0.10", "10.78.0.1"])
def test_vpn_source_cannot_claim_an_existing_host_subnet_or_peer(tmp_path, monkeypatch, address):
    from contractor_runtime.vpn import owner

    commands = []

    def command(*args):
        commands.append(args)
        return 0, json.dumps(
            [
                {
                    "addr_info": [
                        {
                            "family": "inet",
                            "local": "10.77.0.11",
                            "prefixlen": 24,
                            "peer": "10.78.0.1/32",
                        }
                    ]
                }
            ]
        ).encode()

    monkeypatch.setattr(owner, "command", command)
    network = Network("e" * 32, tmp_path)
    with pytest.raises(VPNError):
        network.activate(address, (ipaddress.IPv4Network("10.129.1.2/32"),))
    assert commands == [(owner.IP, "-j", "address", "show")]
    assert network.address is None and not (tmp_path / "record.json").exists()


def test_inline_static_key_comments_remain_data_without_loosening_directives():
    data = PROFILE + b"<tls-auth>\n# 2048 bit OpenVPN static key\nTEST-STATIC-KEY\n</tls-auth>\n"
    result = validate_profile(data)
    assert b"TEST-STATIC-KEY" in result and b"# 2048" not in result
    with pytest.raises(VPNError):
        validate_profile(data + b"up /tmp/script\n")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("version", True),
        ("origins", ["http://MACHINE.htb"]),
        ("origins", ["http://machine.htb:80"]),
        ("aliases", {"machine.htb": 176226562}),
    ],
)
def test_operator_configuration_never_silently_normalizes_selection(key, value):
    data = config()
    data[key] = value
    with pytest.raises(VPNError):
        Config(data)


def test_failed_network_removal_retains_exact_handle_and_fence(tmp_path, monkeypatch):
    from contractor_runtime.vpn import owner

    handle = Network("b" * 32, tmp_path)
    handle.address = "10.251.1.2"
    handle.rule_attempted = handle.fence_attempted = True
    monkeypatch.setattr(
        Network, "links", lambda _: [{"ifname": handle.interface, "ifalias": handle.tag}]
    )
    calls = []

    def failure(*args, **kwargs):
        calls.append(args)
        raise VPNError

    monkeypatch.setattr(owner, "command", failure)
    with pytest.raises(VPNError):
        handle.close()
    assert calls == [(owner.IP, "link", "delete", "dev", handle.interface)]
    assert handle.address == "10.251.1.2"
    assert handle.rule_attempted and handle.fence_attempted


@pytest.mark.parametrize(
    "foreign",
    [[{"type": "unreachable", "dst": "default"}], [{"dst": "10.0.0.0/8", "dev": "foreign"}]],
)
def test_rejected_create_never_removes_foreign_table(tmp_path, monkeypatch, foreign):
    from contractor_runtime.vpn import owner

    calls = []

    def command(*args, **kwargs):
        calls.append(args)
        if args[:4] == (owner.IP, "-j", "route", "show"):
            return 0, json.dumps(foreign).encode()
        return 0, b"[]"

    monkeypatch.setattr(owner, "command", command)
    network = Network("c" * 32, tmp_path)
    with pytest.raises(VPNError):
        network.create()
    assert not network.link_attempted and not network.routes
    network.close()
    network.close()
    assert not any("delete" in call for call in calls)


def test_owned_default_cleanup_retries_then_retires_its_record(tmp_path, monkeypatch):
    from contractor_runtime.vpn import owner

    network = Network("c" * 32, tmp_path)
    network.routes = [["unreachable", "default"]]
    network.save()
    calls = []
    fail = True

    def command(*args, **kwargs):
        calls.append(args)
        if args[:4] == (owner.IP, "-j", "route", "show"):
            return 0, b'[{"type":"unreachable","dst":"default"}]'
        if "delete" in args and fail:
            raise VPNError
        return 0, b"[]"

    monkeypatch.setattr(owner, "command", command)
    with pytest.raises(VPNError):
        network.close()
    assert network.routes == [["unreachable", "default"]]
    recovered = Network(network.token, tmp_path)
    recovered.routes = json.loads((tmp_path / "record.json").read_text())["routes"]
    fail = False
    recovered.close()
    assert recovered.routes == []
    assert json.loads((tmp_path / "record.json").read_text())["routes"] == []
    calls.clear()
    recovered.close()
    assert not any("delete" in call for call in calls)


@pytest.mark.parametrize("changed_endpoint", [False, True])
def test_profile_certificate_is_exclusive_before_dial(tmp_path, monkeypatch, changed_endpoint):
    import os

    from contractor_runtime.vpn import owner

    monkeypatch.setattr(owner, "ROOT", tmp_path)
    first = owner.claim_profile(validate_profile(PROFILE))
    other = (
        PROFILE.replace(b"vpn.example.test", b"relay.example.test") if changed_endpoint else PROFILE
    )
    try:
        with pytest.raises(VPNError):
            owner.claim_profile(validate_profile(other))
    finally:
        os.close(first)
    next_owner = owner.claim_profile(validate_profile(other))
    os.close(next_owner)
    assert len(list((tmp_path / "profiles").iterdir())) == 1


def test_profile_exclusivity_survives_failed_cleanup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from contractor_runtime.vpn import owner

    monkeypatch.setattr(owner, "ROOT", tmp_path)
    handle = owner.Owner(SimpleNamespace(uid=999), "e" * 32, 1)
    handle.profile_lock = owner.claim_profile(validate_profile(PROFILE))

    def fail():
        raise VPNError

    handle.network.close = fail
    with pytest.raises(VPNError):
        handle.close()
    with pytest.raises(VPNError):
        owner.claim_profile(validate_profile(PROFILE))
    handle.network.close = lambda: None
    handle.close()
    descriptor = owner.claim_profile(validate_profile(PROFILE))
    __import__("os").close(descriptor)
