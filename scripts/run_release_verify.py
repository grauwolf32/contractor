"""Serialize full local releases across checkouts before starting any timed work."""

import fcntl
import os
from pathlib import Path
import stat
import sys


def preview(makeflags: str) -> bool:
    # GNU make 3.81 can put e.g. "--no-print-directory -nk" before
    # assignments, newer versions put bare short flags first.
    for flag in makeflags.split():
        if flag == "--" or "=" in flag:
            break
        if not flag.startswith("--") and set(flag).intersection("nqt"):
            return True
    return False


def run(command: list[str], lock: Path) -> None:
    # Recursive $(MAKE) recipes execute even for make -n. Let the submake
    # expand its real graph without waiting on the enclosing release's lock.
    if not preview(os.environ.get("MAKEFLAGS", "")):
        # Keep one inode across worktrees, users and per-process TMPDIRs.
        # Never unlink it: a waiter may already hold a descriptor to it.
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            fd = os.open(lock, flags | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            # Linux can reject O_CREAT on another user's file in /tmp.
            fd = os.open(lock, flags)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SystemExit(f"Expected a regular release lock at {lock}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Waiting for another local release-verify to finish", file=sys.stderr, flush=True)
            fcntl.flock(fd, fcntl.LOCK_EX)
        # Make owns the lock until it exits, including failed and interrupted runs.
        os.set_inheritable(fd, True)
    os.execvp(command[0], command)


if __name__ == "__main__":
    run(sys.argv[1:], Path("/tmp/contractor-release-verify.lock"))
