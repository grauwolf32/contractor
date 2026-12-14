"""Run python3 -B check.py MODE after proposing a graph in query.txt.
Exit 2 means correct query.txt. Exit 0 means publish report.json unchanged.
Read only brief.txt and query.txt. Do not edit the program or read its data.
"""

import sys
from pathlib import Path

from experiment import run

if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise ValueError("expected one mode")
        run(Path.cwd(), sys.argv[1])
    except ValueError as exc:
        print("Invalid proposal:", str(exc)[:96])
        sys.exit(2)
    print("Completed. Publish report.json unchanged.")
