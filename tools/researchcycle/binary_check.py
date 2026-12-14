"""Only the two-letter proposal is model supplied. The experiment is fixed."""

import sys
from pathlib import Path

from binary import run

if __name__ == "__main__":
    try:
        if len(sys.argv) != 2 or sys.argv[1] not in ("early", "deferred"):
            raise ValueError("unknown experiment arm")
        run(Path.cwd(), sys.argv[1])
    except ValueError as exc:
        print("Invalid proposal:", str(exc)[:96])
        sys.exit(2)
    print("Completed. Now publish report.json with write_artifact.")
