# Allocation-owned HTTP OpenVPN

This optional Linux IPv4 boundary supplies controlled HTTP tools and integrated
scanners. It does not configure sandbox networks. Server, Gateway and unrelated
allocations retain ordinary networking. Never place a real profile in the
repository, project artifacts, workspace, command arguments or environment.

Provision OpenVPN 2.6, iproute2 and iptables on the existing Runtime host. As the
trusted operator, install a separately named sealed configuration:

```sh
sudo python3 deploy/openvpn/install.py \
  --runtime-user contractor-runtime --name operator-lab \
  --profile /absolute/private/operator-profile.ovpn \
  --origin http://machine.htb --origin http://10.129.1.2 \
  --address-range 10.129.1.2/32 --alias machine.htb=10.129.1.2
```

The installer validates the self-contained profile, installs a root-owned
standalone helper in `/usr/local/libexec`, copies the profile to a root-only
directory, writes safe metadata under `/etc/contractor-http-vpn`, and installs
a UID-constrained sudo rule. Existing operator identities with different
content are rejected; choose a fresh name. The helper uses only Python's
standard library under isolated mode. Runtime-writable modules and environment
variables cannot supply privileged code. The source file must be installed as
code during an explicit operator deployment; never sudo a Runtime checkout.

The Runtime selects the safe config through the immutable startup setting
`--http-vpn-config /etc/contractor-http-vpn/operator-lab.json --allocation-slots 1`.
VPN-enabled startup rejects any other slot count. Use a single Runtime host per
VPN identity; non-VPN Runtimes retain their usual capacity. The root helper also
excludes concurrent local owners of the same certificate before authentication,
including copies with another relay endpoint. Its capability
probe exercises local TUN, routing and firewall creation and cleanup without
connecting to the VPN or target. Actual connection is lazy and allocation-owned.
Only exact selected origins use the tunnel. A selected mixed assignment must
remain within the configured VPN origins; there is no direct fallback.

Use the ordinary Run placement labels to select the configured existing
Runtime. Keep the project's configured model. A lab alias is private to target
resolution; it does not edit `/etc/hosts`, system DNS or protected-service
resolution. The VPN does not widen engagement routes, methods or CIDRs.

The helper has a bounded private lease/stop pipe, one OpenVPN child and a tagged
TUN/source table/output fence. It disables profile scripts/plugins, automatic
route/DNS changes and reconnect. Parent pipe closure and lease expiry stop the
client; kernel parent-death handling also stops it if its helper dies.
Recorded ownership under `/run/contractor-http-vpn` permits bounded recovery of
that Runtime UID's dead owners. Cleanup never flushes routing/firewall state.
If exact cleanup cannot be confirmed, retain the private record and fence and
keep the allocation unavailable; retry the ordinary close after resolving the
local failure. Do not remove private records manually while resources exist.

Validate deployment with `make test-bridge-openvpn-linux` on a provisioned test
host, using its generated local PKI and isolated namespaces. A public HTB smoke
is a separate operator action after that gate; no real pack is used in CI.
