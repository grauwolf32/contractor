"""Exercise capture deadlines with real inherited pipes and an injected clock."""

import contextlib
import errno
import io
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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
    def test_denied_signal_to_exiting_leader_preserves_report_limit(self):
        killpg = os.killpg
        denied = []

        def exiting(pid, signum):
            if signum == signal.SIGTERM:
                denied.append(pid)
                raise PermissionError(errno.EPERM, "exiting")
            return killpg(pid, signum)

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(reports, "sys", platform="darwin"),
            mock.patch.object(os, "killpg", side_effect=exiting),
            self.assertRaisesRegex(ValueError, "test command output line exceeds its bound"),
        ):
            reports.capture(Path(directory) / "report", [sys.executable, "-c", "print('x' * 65537)"])
        self.assertEqual(len(denied), 1)
        with self.assertRaises(ProcessLookupError):
            killpg(denied[0], 0)

    def test_denied_final_signal_does_not_restart_the_grace_period(self):
        leader = mock.Mock(pid=123)
        leader.wait.side_effect = [subprocess.TimeoutExpired("leader", 0), 0, 0]
        signals = [None, None, PermissionError(errno.EPERM, "exiting"), ProcessLookupError()]
        with (
            mock.patch.object(reports, "sys", platform="darwin"),
            mock.patch.object(reports, "time") as clock,
            mock.patch.object(os, "killpg", side_effect=signals) as send,
        ):
            clock.monotonic.side_effect = [0, reports.CLEANUP_GRACE_SECONDS, reports.CLEANUP_GRACE_SECONDS]
            reports._cleanup_group(leader)
        self.assertIn(mock.call(leader.pid, signal.SIGKILL), send.call_args_list)
        self.assertIn(mock.call(timeout=0), leader.wait.call_args_list)
        self.assertEqual(send.call_args, mock.call(leader.pid, 0))

    def test_denied_cleanup_requires_a_reaped_leader_and_absent_group(self):
        for case in ("live", "remaining", "unknown", "other_errno", "other_platform"):
            with self.subTest(case=case):
                leader = mock.Mock(pid=123)
                code = errno.EACCES if case == "other_errno" else errno.EPERM
                denied = PermissionError(code, "denied")
                platform = "linux" if case == "other_platform" else "darwin"
                if case == "live":
                    leader.wait.side_effect = subprocess.TimeoutExpired("leader", 0)
                probe = PermissionError(errno.EPERM, "unknown") if case == "unknown" else None
                with (
                    mock.patch.object(reports, "sys", platform=platform),
                    mock.patch.object(os, "killpg", side_effect=[denied, probe]) as send,
                    self.assertRaises(PermissionError),
                ):
                    reports._cleanup_group(leader)
                if case in ("other_errno", "other_platform"):
                    leader.wait.assert_not_called()
                else:
                    leader.wait.assert_called_once()
                    self.assertLessEqual(leader.wait.call_args.kwargs["timeout"], reports.CLEANUP_GRACE_SECONDS)
                if case in ("remaining", "unknown"):
                    self.assertEqual(send.call_args, mock.call(leader.pid, 0))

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

    def test_capture_keeps_go_diagnostics_out_of_the_event_report(self):
        child = (
            "import json, sys\n"
            "print('go: downloading example.com/dependency v1.2.3', file=sys.stderr)\n"
            "for event in ("
            "{'Action': 'run', 'Package': 'example', 'Test': 'TestPass'},"
            "{'Action': 'pass', 'Package': 'example', 'Test': 'TestPass'},"
            "{'Action': 'pass', 'Package': 'example'}): print(json.dumps(event))\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(reports.capture(report, [sys.executable, "-c", child]), 0)
            self.assertIn("go: downloading", stderr.getvalue())
            self.assertEqual(reports.verify_go_report(report, {"example": ["TestPass"]}), ["example/TestPass"])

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
