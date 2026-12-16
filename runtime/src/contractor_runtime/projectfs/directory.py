"""Package an already authorized workspace subtree, without host paths or timestamps."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable

from contractor_runtime.projectfs.config import WorkspaceLimits
from contractor_runtime.projectfs.errors import WorkspaceStorageError
from contractor_runtime.projectfs.paths import ProjectPathError, normalize_project_path


class _BoundedBuffer(io.BytesIO):
    def __init__(self, maximum: int) -> None:
        super().__init__()
        self._maximum = maximum

    def write(self, data, /) -> int:
        # Includes local headers, rewrites and the final central directory.
        if self.tell() + len(data) > self._maximum:
            raise WorkspaceStorageError("workspace_limit_exceeded")
        return super().write(data)


def directory_archive(
    members: Iterable[tuple[str, bytes | None, int]],
    limits: WorkspaceLimits,
    max_bytes: int,
) -> bytes:
    """Consume sorted relative members one at a time. None denotes a directory."""
    output = _BoundedBuffer(max_bytes)
    expanded = 0
    has_file = False
    # Stored members also pass the workspace reader's compression ratio check.
    with zipfile.ZipFile(output, "w") as archive:
        for index, (name, data, mode) in enumerate(members, start=1):
            if index > limits.max_files:
                raise WorkspaceStorageError("workspace_limit_exceeded")
            # Removing the selected prefix can expose a drive-like first component.
            try:
                if normalize_project_path(name, allow_root=False) != name:
                    raise WorkspaceStorageError("workspace_path_invalid")
            except ProjectPathError:
                raise WorkspaceStorageError("workspace_path_invalid") from None
            info = zipfile.ZipInfo(name + "/" if data is None else name)
            info.create_system = 3
            if data is None:
                info.external_attr = (0o40755 << 16) | 0x10
            else:
                has_file = True
                expanded += len(data)
                if len(data) > limits.max_file_bytes or expanded > limits.max_expanded_bytes:
                    raise WorkspaceStorageError("workspace_limit_exceeded")
                info.external_attr = (0o100644 | (mode & 0o111)) << 16
            archive.writestr(info, data or b"")
    if not has_file:
        raise WorkspaceStorageError("workspace_type_conflict")
    return output.getvalue()
