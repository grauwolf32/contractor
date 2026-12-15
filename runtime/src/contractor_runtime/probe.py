"""Bounded, output-free local dependency probes."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence

from contractor_runtime.core.process import run_probe
from contractor_runtime.threads import to_thread_until_done


async def executable_responds(name: str, arguments: Sequence[str]) -> bool:
    """Return whether one PATH-resolved executable completes successfully.

    The coordinator owns the timeout. This helper owns child cleanup when that
    timeout cancels it and deliberately discards all child output.
    """

    executable = await to_thread_until_done(shutil.which, name, name="probe-which")
    if executable is None:
        return False
    environment = {
        "PATH": os.environ.get("PATH", os.defpath),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "CI": "1",
        "NO_COLOR": "1",
        "NO_UPDATE_NOTIFIER": "1",
    }
    return await run_probe((executable, *arguments), env=environment)
