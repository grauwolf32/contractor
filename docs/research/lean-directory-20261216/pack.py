"""Reproduce the exact Worker input without either proof or the numerical answer."""

import hashlib
import sys
import zipfile
from pathlib import Path

FILES = ["TASK.md", "check.py", "proof/Proof.lean"]


def pack(target):
    source = Path(__file__).parent / "input"
    with zipfile.ZipFile(target, "x") as archive:
        for path in FILES:
            entry = zipfile.ZipInfo(path)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, (source / path).read_bytes())
    print(hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
