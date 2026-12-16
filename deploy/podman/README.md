# Rootless Podman image and local deployment

Provision explicitly on a supported **rootless Podman + systemd cgroup v2** host.
The exact allocation cgroup must expose writable `cgroup.freeze` and
`cgroup.kill`. A pidfd-capable kernel/libc is required. Unsupported delegation
fails closed; there is no privileged or process-group-only fallback.

For task-specific tools keep the mandatory bootstrap image installed and
configure [selected environments](../../runtime/PODMAN.md#selected-environments).
Use the same service UID, rootless store and supervisor contract on each
image. Preload and recovery require host access to an approved OCI mirror
and a local skopeo executable. Existing single-image deployments need neither.

The Containerfile pins the official Python 3.13 Slim multi-platform index.
The offline build verifies Python, pip and the following commands.

- Shells and text tools include `sh`, `bash`, `awk`, `grep`, `sed`, `find`,
  `xargs`, `diff`, `sort`, `cut`, `tr`, `wc`, `head`, `tail` and `cat`.
- File tools include `ls`, `cp`, `mv`, `rm`, `mkdir`, `du`, `df`, `tar`, `gzip`
  and `sha256sum`. Python's standard library handles JSON and ZIP files.

The only added executable is a small inert, isolated Python PID 1 that reaps
orphans. It runs as namespace root, mapped to a **subordinate host UID**, with
all capabilities dropped. Workloads must use `podman exec --user=<host UID>:<host
GID>` under keep-id; they must never use the image's root default. The root
filesystem is read-only and HOME is writable `/tmp` tmpfs. There is no command
socket, token, interpreter session or workload-controlled input to PID 1.

The host guardian lives in the Runtime package, **not in this image**. Neither
its inherited socket/pidfd/cgroup descriptors nor host engine access is mounted
or passed to workload processes. See [the trust and protocol contract](../../runtime/PODMAN.md#host-guardian-and-image-v31-003).

Use a Linux host with local Podman (not a remote connection or `podman machine`),
a working user systemd session/DBus, subordinate UID/GID mappings in `/etc/subuid`
and `/etc/subgid`, and an installed seccomp policy. Keep the user manager alive
while Runtime owners/guardians recover; an administrator may provision lingering
for a dedicated service account. Check under that same unprivileged account:

```sh
id -u
podman --remote=false info --format json
systemctl --user is-system-running
```

Require rootless=true, cgroupVersion=v2, cgroupManager=systemd and
seccompEnabled=true. A degraded user manager is not itself proof of incompatibility;
the mandatory gate tests the actual delegated container cgroup and mount access.
No `sudo podman`, disabling SELinux/seccomp, recursive chown or privileged fallback
is part of this setup. Dedicated binds use private SELinux relabeling when applicable.

Provision the pinned base explicitly (this one operator step can use the registry;
allocation and startup never pull):

```sh
podman pull docker.io/library/python@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
```

For an air-gapped host, transfer a trusted image archive and load it into this
same user's store before building. Build from the repository root, offline:

```sh
podman build --pull=never --network=none \
  -t localhost/contractor-python:3.13-slim \
  -f deploy/podman/Containerfile deploy/podman
podman image inspect localhost/contractor-python:3.13-slim --format '{{.RepoDigests}}'
```

Copy a displayed `localhost/contractor-python@sha256:...` reference into
`CONTRACTOR_TEST_PODMAN_IMAGE` (do not use a mutable tag or image ID), then run:

```sh
podman image inspect "${CONTRACTOR_TEST_PODMAN_IMAGE:?set the preinstalled digest reference}"
make test-podman-supervisor
make test-podman-workflow
```

If `RepoDigests` is empty, do not guess from the image ID: provision a digest-addressable
manifest via your approved image distribution process, then verify `image inspect`
by that exact reference. The [Podman build reference](https://docs.podman.io/en/latest/markdown/podman-build.1.html)
documents the explicit offline build options. The gate
does not build, pull or repair prerequisites. Missing configuration, an unpinned
image, incompatible image/host or failed isolation test fails the gate. It
creates uniquely owned test containers and removes only those exact resources.
Ordinary pytest intentionally skips this opt-in real-host module; that is not
a substitute for the explicit real gate.

After the gates pass, follow the exact [Runtime environment and sample workflow
recipe](../../runtime/README.md#local-podman-workflow). Positive capabilities are
opt-in and require local/direct storage. Default limits are 2 CPUs, 2 GiB memory,
256 PIDs, 256 MiB `/tmp`, 300 seconds maximum command duration (60 seconds when a
tool call omits its timeout), 30 seconds prepare, 5 seconds stop grace, 32 KiB
preview per stream and 1 MiB combined command output. Scope swap has a verified
finite upper bound. The [workspace quota](#workspace-volumes) is optional. Each selected
allocation gets one container after hydration; it is stopped during finalization
and removed before workspace cleanup/release. Run `make test-podman-release`
with both `CONTRACTOR_TEST_PODMAN_IMAGE` and `CONTRACTOR_TEST_DATABASE_URL` set
for the mandatory real-container and PostgreSQL evidence. Neither prerequisites
nor real checks are skipped by that gate. See the [verification record](../../runtime/PODMAN.md#release-verification-v31-008);
Both that gate and repository-wide `make verify` passed for V31-008; rerun
them when changing the implementation or validating a deployment host.

## Workspace volumes

Use the approved Python 3 image selected by `CONTRACTOR_PODMAN_IMAGE` for both
Podman profiles. The workspace quota is off by default. To enable it for a
Runtime with two concurrent allocations, prepare **two** dedicated filesystems
and pass `--allocation-slots 2` to the Runtime. With the default four slots,
prepare four filesystems.

1. Stop the Runtime and finish owner recovery before changing mounts. Use the
   existing dedicated local `CONTRACTOR_WORKSPACE_WORK_ROOT`. Mount one private,
   fixed-size Linux filesystem (for example ext4) directly under it for each
   slot. Name the mounts `podman-slot-1`, `podman-slot-2` and so on. Use distinct
   devices and keep the parent on a different device. Give each mounted root
   to the Runtime service UID with mode `0700`. Keep scratch storage separate.
2. Provision 2 GiB per slot by default. Allow space for inputs, filesystem
   metadata and temporary writes. The Runtime checks total filesystem capacity
   (`f_blocks × f_frsize`), so free space on a larger disk cannot satisfy the
   check. Never share, resize, replace or unmount these filesystems while
   running. Host provisioning stays outside the rootless Runtime.
3. Set `CONTRACTOR_PODMAN_WORKSPACE_QUOTA=true` before starting the service.
   For a different ceiling set `CONTRACTOR_PODMAN_WORKSPACE_BYTES` as well.
   Confirm `podmanBindDiskQuotaEnforced=true` and the expected
   `podmanWorkspaceBytes` in the successful startup diagnostic. Missing or
   unsuitable volumes withhold both Podman profiles. With the switch off,
   Runtime imposes no quota on this bind.

For an isolated verification, prepare a separate disposable test root with
two 16 MiB ext4 mounts using the same names. Set
`CONTRACTOR_TEST_PODMAN_VOLUME_ROOT` to that root, set
`CONTRACTOR_TEST_PODMAN_IMAGE` to the approved digest and run from `runtime/`:

```sh
CONTRACTOR_RUN_PODMAN_SUPERVISOR_GATE=1 uv run --locked pytest -W error tests/test_podman_volumes.py
```

The test fills one volume and verifies sibling writes and clean reuse. Use
only dedicated test mounts. The operator owns their removal after the test.

## Offline Python wheels

By default no application libraries are installed or bundled. To make
packages available offline, place approved, hash-verified `.whl` files in
`deploy/podman/wheels/` **before** the build above. Include all transitive
dependencies and match Python 3.13, Linux and the target architecture. Use a
separate build context per target. The wheels are ignored by Git. The build
copies them to `/opt/contractor/wheels` without executing installation code.
Keep unrelated files and credentials out of the build context.

Select the resulting immutable digest with `--podman-image`. In an offline
allocation run `python3 -m pip install --user PACKAGE` with the approved
distribution name. The package becomes available to later commands in that
allocation. A missing wheel fails locally. User installs share the private
`/tmp` budget. The Runtime never builds or pulls an image during allocation.

## Service-manager lifetime and recovery

For foreground development, signal only the Runtime process with SIGTERM and
allow cleanup to finish. For a user service, adapt
[`contractor-runtime.service.example`](contractor-runtime.service.example), using
the installed virtualenv entrypoint directly (no `uv run`/shell wrapper as MainPID).
Copy the Runtime recipe's environment values into the referenced private
EnvironmentFile as `NAME=value` lines, with absolute paths and the real image
digest; shell `$PWD` expansion is not supported there. Do not put model credentials
in the image or mounts. Install/start the unit explicitly only after configuring
its working directory, executable and environment file.

The example uses `KillMode=mixed` with `SendSIGKILL=no`: stop signals the Runtime,
but must not kill its independently recovering owner/guardian descendants.
Unlike the default cgroup-wide kill, this preserves their cleanup authority.
`Restart=no` leaves restart/recovery an explicit operator decision. See
[systemd's kill-policy definition](https://github.com/systemd/systemd/blob/main/man/systemd.kill.xml).
Do not replace these settings with `control-group`, enable cgroup-wide timeout
escalation, or put the whole user slice under a watchdog that kills the guardian.
`systemctl stopped` is not a receipt that container writers are absent.

Keep the stable owner, nonzero UID, image policy and dedicated scratch/project
roots unchanged across restarts. Owner-scoped labels plus exact ID/name checks
identify only this Runtime's containers. On Runtime EOF or a stalled heartbeat,
the surviving owner and independent kernel guardian stop writers. Restart with
the same settings: recovery takes the owner lock and confirms removal before
any orphan bind deletion, probes or registration. If the previous owner still
holds the lock, startup fails safely; let it finish and retry. If the Runtime
has a completed failed `podman create`, normal cleanup releases the lock after
creation-filtered discovery confirms absence. Ambiguous outcomes and failed
discovery keep the lock until recovery can confirm removal. If the Runtime itself
is stuck, first isolate/drain its slot; any operator SIGKILL must target
the resolved Runtime PID only, never the service cgroup.

For teardown: drain the slot in Control Plane, stop Runtime, and allow its owner
to finish. Inspect only the configured owner, for example (read-only):

```sh
podman ps -a --filter label=io.contractor.sandbox.managed=1 \
  --filter label=io.contractor.sandbox.owner=local-podman-runtime
```

No global `podman prune`, bulk label deletion, PID guessing or deletion of mounted
directories is a recovery mechanism. If cleanup is uncertain, retain the slot
fence, owner records and both roots; fix the host prerequisite and retry recovery.
Never remove `.contractor-podman-owner-v1` markers to bypass a different owner or
disable Podman against an old root. Migration to another owner/account requires
confirmed old-container removal and new dedicated roots. Same-user host tampering,
killing owners/guardians, user-manager shutdown and indefinitely blocked kernel
operations are outside the bounded-success guarantee.

## Networked Workers

`podman-network@1` uses the same approved image and lifecycle as `podman@1`,
with rootless `pasta` networking. Install `pasta` on the host, enable
`--podman-network-enabled true` alongside the existing Podman startup settings,
and explicitly select the new profile in the Worker's AgentTemplate. The
Runtime advertises it only after its own complete probe and confirmed cleanup.
The network profile does not inherit HTTP proxy/target-policy routing or managed
credentials; deployment networking owns egress controls. See
[the Runtime contract](../../runtime/PODMAN.md#networked-sandbox).
