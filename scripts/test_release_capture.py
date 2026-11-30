"""Exercise capture deadlines with real inherited pipes and an injected clock."""

import contextlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import release_test_reports as reports


def capture_until_deadline(case, root, command):
    # The child publishes readiness before advancing the capture clock.
    # No machine-speed or elapsed-time assertion is needed.
    runner = (
        "import sys, time\nfrom pathlib import Path\nfrom types import SimpleNamespace\n"
        f"sys.path.insert(0, {str(Path(reports.__file__).parent)!r})\n"
        "import release_test_reports as reports\n"
        "clock = time.monotonic\n"
        "reports.time = SimpleNamespace(sleep=time.sleep, monotonic=lambda: "
        f"clock() + (61 if Path({str(root / 'ready')!r}).exists() else 0))\n"
        f"reports.capture(Path({str(root / 'report')!r}), "
        f"[sys.executable, '-c', {command!r}], timeout_seconds=60)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", runner], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=15)
        case.assertNotEqual(process.returncode, 0, stdout)
        case.assertIn("TimeoutError: test command deadline expired", stderr)
        with case.assertRaises(ProcessLookupError):
            os.kill(int((root / "leader").read_text()), 0)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        for name in ("leader", "detached"):
            path = root / name
            if path.exists():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(int(path.read_text()), signal.SIGKILL)
        process.communicate(timeout=10)


class CaptureDeadlineTest(unittest.TestCase):
    def test_deadline_closes_retained_pipes_without_waiting_for_detached_child(self):
        for partial in (False, True):
            with self.subTest(partial=partial), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                ready, leader_pid, detached_pid = (root / name for name in ("ready", "leader", "detached"))
                detached = (
                    "import os, signal\nfrom pathlib import Path\n"
                    f"Path({str(detached_pid)!r}).write_text(str(os.getpid()))\n"
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    f"Path({str(ready)!r}).touch()\n"
                    f"os.write(1, {b'partial' if partial else b'ready\n'!r})\n"
                    "signal.pause()\n"
                )
                leader = (
                    "import os, signal, subprocess, sys\nfrom pathlib import Path\n"
                    f"Path({str(leader_pid)!r}).write_text(str(os.getpid()))\n"
                    f"subprocess.Popen([sys.executable, '-c', {detached!r}], start_new_session=True)\n"
                    "signal.pause()\n"
                )
                capture_until_deadline(self, root, leader)

    def test_capture_preserves_split_unicode_newlines_and_final_partial_line(self):
        text = "данные\r\n終わり"
        child = (
            "import os\n"
            f"for byte in {text.encode('utf-8')!r}: os.write(1, bytes([byte]))\n"
        )
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            report = Path(directory) / "report"
            self.assertEqual(reports.capture(report, [sys.executable, "-c", child]), 0)
            self.assertEqual(report.read_text(), "Invalid test event: данные\nInvalid test event: 終わり")


if __name__ == "__main__":
    unittest.main()
