"""Packaged as check.py. Read calculator.py as text only. Never import it."""

import sys
from pathlib import Path

from business import run

if __name__ == "__main__":
    try:
        run(Path.cwd())
    except ValueError as exc:
        print("Invalid proposal:", str(exc)[:96])
        sys.exit(2)
    print("Completed. Publish report.json now.")
