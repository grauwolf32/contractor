"""Drive the real local release make rules with small, isolated recipes."""

import os
from pathlib import Path
import select
import signal
import subprocess
import tempfile
import unittest

from run_release_verify import preview


ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = """
RELEASE_STAGES := first second release-verify-process-a release-verify-process-b release-verify-process-c
include make/release-local.mk

.PHONY: require-database runtime-venv
first: require-database runtime-venv
first second require-database runtime-venv:
	@echo stage-$@
	@test "$@" != "$(FAIL)"

$(LOCAL_PROCESS_STAGES): require-database runtime-venv
	@echo stage-$@
	@if test "$(HOLD)" = yes; then case "$@" in \\
	  *-b) test -f release-verify-process-a.done || exit 1 ;; \\
	  *) read ready < "$@.fifo" && touch "$@.done" ;; \\
	esac; fi
	@test "$@" != "$(FAIL)"
"""
SETUP = ["stage-require-database", "stage-runtime-venv", "stage-first", "stage-second"]
A, B, C = ["stage-release-verify-process-" + suffix for suffix in "abc"]


class LocalReleaseTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def start(self, name, *flags):
        directory = self.root / name
        directory.mkdir(exist_ok=True)
        if not (directory / "Makefile").exists():
            (directory / "Makefile").write_text(MAKEFILE)
            (directory / "make").symlink_to(ROOT / "make")
            (directory / "scripts").mkdir()
            # Use a private lock shared by both synthetic worktrees. This
            # test also runs inside the real release while its lock is held.
            (directory / "scripts/run_release_verify.py").write_text(
                "import runpy, sys\nfrom pathlib import Path\n"
                f"run = runpy.run_path({str(ROOT / 'scripts/run_release_verify.py')!r})['run']\n"
                "run(sys.argv[1:], Path('../lock'))\n"
            )
        env = os.environ.copy()
        for key in ("MAKEFLAGS", "MAKELEVEL", "MAKEOVERRIDES", "MFLAGS"):
            env.pop(key, None)
        process = subprocess.Popen(
            ["make", "--no-print-directory", *flags, "release-verify"], cwd=directory,
            start_new_session=True, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, bufsize=0,
        )
        self.addCleanup(self.stop, process)
        return process

    @staticmethod
    def stop(process):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        process.stdout.close()

    def event(self, process):
        # Wait for explicit events. Timeouts only prevent a broken test hanging CI.
        while True:
            self.assertTrue(select.select([process.stdout], [], [], 15)[0], "no event from make")
            line = process.stdout.readline().decode().strip()
            self.assertTrue(line, "make exited before sending an event")
            if line.startswith(("stage-", "Waiting for")):
                return line

    @staticmethod
    def finish(process):
        output, _ = process.communicate(timeout=15)
        return [line for line in output.decode().splitlines() if line.startswith("stage-")]

    def hold_first(self, *flags):
        (self.root / "one").mkdir()
        barriers = {}
        for stage in (A, C):
            path = self.root / "one" / (stage.removeprefix("stage-") + ".fifo")
            os.mkfifo(path)
            barriers[stage] = os.open(path, os.O_RDWR)
            self.addCleanup(os.close, barriers[stage])
        first = self.start("one", "-j8", "HOLD=yes", *flags)
        self.assertEqual([self.event(first) for _ in SETUP], SETUP)
        self.assertCountEqual([self.event(first), self.event(first)], [A, C])
        second = self.start("two")
        self.assertIn("Waiting for another local release", self.event(second))
        return first, second, barriers

    def test_interrupted_owner_releases_queue(self):
        first, second, _ = self.hold_first()
        os.killpg(first.pid, signal.SIGTERM)
        self.assertNotEqual(first.wait(timeout=15), 0)
        self.assertCountEqual(self.finish(second), [*SETUP, A, B, C])
        self.assertEqual(second.returncode, 0)

    def test_queue_across_worktrees_and_bounded_dispatch(self):
        first, second, barriers = self.hold_first("FAIL=" + C.removeprefix("stage-"))
        dry = self.start("two", "-nk")
        self.assertEqual(self.finish(dry), [])
        self.assertEqual(dry.returncode, 0)
        os.write(barriers[A], b"done\n")
        self.assertEqual(self.event(first), B)
        os.write(barriers[C], b"done\n")
        self.assertEqual(self.finish(first), [])
        self.assertNotEqual(first.returncode, 0)
        self.assertCountEqual(self.finish(second), [*SETUP, A, B, C])
        self.assertEqual(second.returncode, 0)

    def test_failure_modes(self):
        for flags, fail, expected in (
            ([], "first", SETUP[:-1]),
            (["-k"], "first", [*SETUP, A, B, C]),
            (["-k"], "runtime-venv", [SETUP[0], SETUP[1], SETUP[3]]),
            (["-k"], "release-verify-process-a", [*SETUP, A, B, C]),
        ):
            with self.subTest(flags=flags, fail=fail):
                process = self.start("fail", *flags, "FAIL=" + fail)
                self.assertCountEqual(self.finish(process), expected)
                self.assertNotEqual(process.returncode, 0)

    def test_makeflags(self):
        for flags in ("nk --no-print-directory", " --no-print-directory -nk", "q", "t"):
            self.assertTrue(preview(flags))
        for flags in ("", "k --no-print-directory", " --jobserver-fds=3,4 -j -- note=nt"):
            self.assertFalse(preview(flags))
