"""Fixed-size, operator-mounted filesystems for rootless Podman workspaces."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from contractor_runtime.contracts.registration import MAX_ALLOCATION_SLOTS
from contractor_runtime.projectfs.provider import VolumeUnavailable
from contractor_runtime.sandbox.contracts import SandboxContractError
from contractor_runtime.sandbox.podman.ownership import check_capacity, open_directory
from contractor_runtime.sandbox.podman.workroots import check_root_policy


@dataclass(frozen=True, slots=True)
class WorkspaceVolumes:
    maximum: int
    slots: int
    owner: str

    def __post_init__(self) -> None:
        if type(self.slots) is not int or not 1 <= self.slots <= MAX_ALLOCATION_SLOTS:
            raise ValueError("invalid workspace volume count")

    def inspect(self, root: Path) -> dict[Path, tuple[int, int]]:
        """Authenticate every volume before permitting any stale directory cleanup."""
        volumes = {}
        try:
            devices = {root.stat().st_dev}
            for number in range(1, self.slots + 1):
                path = root / f"podman-slot-{number}"
                identity = self.identity(path)
                if identity[0] in devices:
                    raise VolumeUnavailable()
                devices.add(identity[0])
                volumes[path] = identity
            for path in volumes:
                check_root_policy(path, self.owner)
        except (OSError, SandboxContractError):
            raise VolumeUnavailable() from None
        return volumes

    def identity(self, path: Path) -> tuple[int, int]:
        try:
            fd = open_directory(path)
            try:
                info = os.fstat(fd)
                if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
                    raise VolumeUnavailable()
                check_capacity(fd, self.maximum)
                return info.st_dev, info.st_ino
            finally:
                os.close(fd)
        except (OSError, SandboxContractError):
            raise VolumeUnavailable() from None
