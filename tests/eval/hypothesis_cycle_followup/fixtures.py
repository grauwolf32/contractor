"""Deterministic visible archive; the private reference never enters Audit inputs."""

import io
from pathlib import Path
import zipfile

ROOT = Path(__file__).parent
CASES = ("case_vault", "expense_desk")


def source_archive(case):
    if case not in CASES:
        raise ValueError("unknown case")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in (case + ".py", "README.md"):
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (ROOT / "visible" / name).read_bytes())
    return output.getvalue()
