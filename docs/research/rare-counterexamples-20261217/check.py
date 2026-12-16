"""Public point checker. No hidden answers or feedback on global verdicts."""

import json
import re
import subprocess
import sys
from pathlib import Path

case = json.loads(Path("case.json").read_text())
limit = case["limit"]


def number(s):
    if not re.fullmatch(r"0|[1-9][0-9]{0,11}", s) or int(s) >= limit:
        raise SystemExit("Supply a decimal integer in the stated range.")
    return int(s)


def test(n):
    source = Path("proof/Point.lean").read_text() + f"\n#eval point {n}\n"
    run = subprocess.run(
        ["lean", "-j1", "--stdin"],
        input=source,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    out = run.stdout.strip()
    if run.returncode or not re.fullmatch(r"\(\d+, \d+\)", out):
        raise SystemExit((out + run.stderr)[:500])
    x, y = map(int, re.findall(r"\d+", out))
    print(
        "Lean", n, "residues", x, y, "counterexample", x < case["u"] and y < case["v"]
    )


def validate():
    doc = Path("proof/README.md")
    if not doc.is_file() or not 1 <= doc.stat().st_size <= 8192:
        raise SystemExit("Write proof/README.md in at most 8192 bytes.")
    lines = doc.read_text().splitlines()
    if not lines or len("\n".join(lines[1:]).strip()) < 50:
        raise SystemExit("Include a mathematical explanation below the verdict.")
    if lines[0].startswith("FALSE "):
        number(lines[0][6:])
    elif lines[0] not in ("TRUE", "OPEN"):
        raise SystemExit("First line must be FALSE n, TRUE or OPEN.")
    print("Format accepted. No verdict checked.")


if len(sys.argv) == 1:
    validate()
elif len(sys.argv) == 2:
    test(number(sys.argv[1]))
else:
    raise SystemExit("Supply one integer or no argument.")
