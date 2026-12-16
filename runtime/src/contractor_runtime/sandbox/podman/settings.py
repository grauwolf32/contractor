"""Immutable operator policy. Parsing never invokes Podman or provisions images."""

from __future__ import annotations

import argparse
import math
import platform
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from contractor_runtime.sandbox.contracts import (
    DEFAULT_COMMAND_SECONDS,
    SandboxContractError,
    SandboxErrorCode,
)
from contractor_runtime.strict_json import strict_json_loads

NETWORKED_MODE = "pasta"
IMAGE_PATH = "/usr/local/bin:/usr/bin:/bin"
USER_BASE = "/tmp/.local"
OFFLINE_WHEELS = "/opt/contractor/wheels"

PODMAN_LIMIT_CEILINGS = MappingProxyType(
    {
        "cpus": 64,
        "memory_bytes": 64 << 30,
        "pids": 4096,
        "tmpfs_bytes": 4 << 30,
        "workspace_bytes": 64 << 30,
        "command_max_seconds": 3600,
        "prepare_max_seconds": 120,
        "stop_grace_seconds": 30,
        "preview_bytes": 1 << 20,
        "output_max_bytes": 16 << 20,
    }
)
_IMAGE = re.compile(r"[a-z0-9]+(?:[._:/-][a-z0-9]+)*@sha256:[0-9a-f]{64}")
_OWNER = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")


@dataclass(frozen=True, slots=True)
class PodmanSettings:
    image_policy: str | None = field(default=None, repr=False)
    enabled: bool = False
    network_enabled: bool = False
    image: str | None = field(default=None, repr=False)
    owner: str | None = field(default=None, repr=False)
    cpus: float = 2.0
    memory_bytes: int = 2 << 30
    pids: int = 256
    tmpfs_bytes: int = 256 << 20
    workspace_quota: bool = False
    workspace_bytes: int = 2 << 30
    command_max_seconds: int = 300
    prepare_max_seconds: int = 30
    stop_grace_seconds: int = 5
    preview_bytes: int = 32 << 10
    output_max_bytes: int = 1 << 20

    def __post_init__(self) -> None:
        if type(self.workspace_quota) is not bool:
            raise ValueError("podman workspace quota must be boolean")
        if type(self.network_enabled) is not bool:
            raise ValueError("podman network enabled must be boolean")
        if self.network_enabled and not self.enabled:
            raise ValueError("podman network requires enabled podman")
        if type(self.enabled) is not bool:
            raise ValueError("podman enabled must be boolean")
        if self.image is not None and (
            not isinstance(self.image, str)
            or len(self.image) > 512
            or _IMAGE.fullmatch(self.image) is None
        ):
            raise ValueError("podman image must be a bounded repository@sha256 digest reference")
        if self.owner is not None and (
            not isinstance(self.owner, str) or _OWNER.fullmatch(self.owner) is None
        ):
            raise ValueError("podman owner must be a stable lowercase service identifier")
        if self.enabled and (self.image is None or self.owner is None):
            raise ValueError("enabled podman requires image and owner")
        for name, ceiling in PODMAN_LIMIT_CEILINGS.items():
            value = getattr(self, name)
            valid_type = type(value) in (int, float) if name == "cpus" else type(value) is int
            if not valid_type or not 0 < value <= ceiling or not math.isfinite(value):
                raise ValueError(f"podman {name} must be positive and at most {ceiling}")
        if self.image_policy is not None:
            policy = parse_policy(self.image_policy)
            if not self.enabled or len({self.image, *(item.image for item in policy.images)}) > 8:
                raise ValueError("image policy requires enabled Podman and at most eight images")
        if self.command_max_seconds < DEFAULT_COMMAND_SECONDS:
            raise ValueError(
                f"podman command maximum must be at least {DEFAULT_COMMAND_SECONDS} seconds"
            )
        if 2 * self.preview_bytes > self.output_max_bytes:
            raise ValueError("podman combined output maximum must cover both previews")
        if self.tmpfs_bytes > self.memory_bytes:
            raise ValueError("podman tmpfs maximum must not exceed memory maximum")

    def image_for(self, pin: str | None) -> str:
        if pin is None and self.image is not None:
            return self.image
        if self.image_policy is not None:
            for item in parse_policy(self.image_policy).images:
                if item.pin == pin:
                    return item.image
        raise SandboxContractError(SandboxErrorCode.INCOMPATIBLE)

    @property
    def workspace_limit(self) -> int | None:
        return self.workspace_bytes if self.workspace_quota else None

    def validate_network(self, mode: str) -> None:
        if mode != "none" and (not self.network_enabled or mode != NETWORKED_MODE):
            raise SandboxContractError(SandboxErrorCode.INCOMPATIBLE)

    @property
    def command_cleanup_reserve_seconds(self) -> int:
        """Part of a command's budget kept for stop and removal (at most half)."""
        return self.stop_grace_seconds + 1


def add_podman_arguments(parser: argparse.ArgumentParser, values: Mapping[str, str]) -> None:
    defaults = PodmanSettings()
    parser.add_argument(
        "--podman-image-policy", default=values.get("CONTRACTOR_PODMAN_IMAGE_POLICY")
    )
    parser.add_argument(
        "--podman-enabled",
        type=_boolean,
        default=values.get("CONTRACTOR_PODMAN_ENABLED", "false"),
    )
    parser.add_argument(
        "--podman-network-enabled",
        type=_boolean,
        default=values.get("CONTRACTOR_PODMAN_NETWORK_ENABLED", "false"),
    )
    parser.add_argument(
        "--podman-workspace-quota",
        type=_boolean,
        default=values.get("CONTRACTOR_PODMAN_WORKSPACE_QUOTA", "false"),
    )
    for name in ("image", "owner", *PODMAN_LIMIT_CEILINGS):
        parser.add_argument(
            "--podman-" + name.replace("_", "-"),
            type=float if name == "cpus" else (str if name in {"image", "owner"} else int),
            default=values.get(
                "CONTRACTOR_PODMAN_" + name.upper(),
                None if name == "workspace_bytes" else getattr(defaults, name),
            ),
        )


def podman_settings(parser: argparse.ArgumentParser, args: argparse.Namespace) -> PodmanSettings:
    try:
        if args.podman_workspace_bytes is not None and not args.podman_workspace_quota:
            parser.error("--podman-workspace-bytes requires --podman-workspace-quota true")
        policy = None
        if args.podman_image_policy is not None:
            try:
                with Path(args.podman_image_policy).open("rb") as source:
                    policy = source.read(16385).decode("utf-8")
            except (OSError, UnicodeError):
                parser.error("cannot read Podman image policy")
        return PodmanSettings(
            image_policy=policy,
            workspace_quota=args.podman_workspace_quota,
            **{
                name: getattr(args, "podman_" + name)
                for name in ("enabled", "network_enabled", "image", "owner", *PODMAN_LIMIT_CEILINGS)
                if getattr(args, "podman_" + name) is not None
            },
        )
    except ValueError as error:
        parser.error(str(error))


def _boolean(raw: str) -> bool:
    if raw not in {"true", "false"}:
        raise argparse.ArgumentTypeError("must be true or false")
    return raw == "true"


@dataclass(frozen=True, slots=True)
class Image:
    image: str = field(repr=False)
    compressed_bytes: int
    expanded_bytes: int
    preload: bool

    @property
    def pin(self) -> str:
        arch = {"aarch64": "arm64", "arm64": "arm64", "x86_64": "amd64", "amd64": "amd64"}.get(
            platform.machine()
        )
        if not arch:
            raise ValueError("unsupported Podman platform")
        return arch + "@" + self.image.split("@")[1]


@dataclass(frozen=True, slots=True)
class ImagePolicy:
    quota_bytes: int
    reserve_bytes: int
    images: tuple[Image, ...]


def parse_policy(raw: str) -> ImagePolicy:
    """Parse once at the trust boundary. Only immutable text crosses the owner socket."""
    try:
        if not isinstance(raw, str) or len(raw.encode()) > 16384:
            raise ValueError
        obj = strict_json_loads(raw)
        if (
            set(obj) != {"quota_bytes", "reserve_bytes", "images"}
            or not isinstance(obj["images"], list)
            or not 1 <= len(obj["images"]) <= 8
        ):
            raise ValueError
        policy = ImagePolicy(
            obj["quota_bytes"], obj["reserve_bytes"], tuple(Image(**v) for v in obj["images"])
        )
        if (
            any(type(n) is not int or n <= 0 for n in (policy.reserve_bytes, policy.quota_bytes))
            or not policy.reserve_bytes < policy.quota_bytes <= 1 << 40
        ):
            raise ValueError
        seen = set()
        for v in policy.images:
            if (
                not isinstance(v.image, str)
                or len(v.image) > 512
                or not _IMAGE.fullmatch(v.image)
                or not re.fullmatch(
                    r"[a-z0-9]+(?:[.-][a-z0-9]+)*(?::[0-9]{1,5})?/[a-z0-9]+(?:[._/-][a-z0-9]+)*",
                    v.image.split("@")[0],
                )
            ):
                raise ValueError
            host = v.image.split("/", 1)[0]
            if host != "localhost" and "." not in host and ":" not in host:
                raise ValueError
            if ":" in host and not 1 <= int(host.split(":")[1]) <= 65535:
                raise ValueError
            if (
                type(v.preload) is not bool
                or v.pin in seen
                or any(
                    type(n) is not int or not 0 < n <= 64 << 30
                    for n in (v.compressed_bytes, v.expanded_bytes)
                )
                or v.compressed_bytes + v.expanded_bytes + policy.reserve_bytes > policy.quota_bytes
            ):
                raise ValueError
            seen.add(v.pin)
        return policy
    except (ValueError, TypeError, KeyError, RecursionError):
        raise ValueError("invalid Podman image policy") from None
