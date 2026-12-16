"""Public checks using only the supplied candidate forms."""

import json
import re
import subprocess
from pathlib import Path


def require(cond, label):
    if not cond:
        raise ValueError(label)


def parse(text, case):
    require(len(text.encode()) <= 8192, "Keep report within 8192 bytes")
    lines = text.splitlines()
    if "new" in case:
        require(
            lines and lines[0] in {"H1", "H2", "H3", "OUTSIDE", "OPEN"}, "Verdict line"
        )
        require(len("\n".join(lines[1:]).strip()) >= 20, "Explain your verdict")
        return lines[0]
    require(
        len(lines) >= 10 and not lines[8] and len("\n".join(lines[9:]).strip()) >= 24,
        "Eight points, blank line and explanation",
    )
    seen = {tuple(a[:2]) for a in case["initial"]}
    batch = []
    for line in lines[:8]:
        require(re.fullmatch(r"(?:0|[1-9][0-9]?) (?:0|[1-9][0-9]?)", line), "Use x y")
        x, y = map(int, line.split())
        require(
            x < 64 and y < 64 and (x, y) not in seen,
            "Use distinct fresh points in 0..63",
        )
        seen.add((x, y))
        batch.append([x, y])
    return batch


if __name__ == "__main__":
    case = json.loads(Path("case.json").read_bytes())
    vals = parse(Path("proof/README.md").read_text(), case)
    if isinstance(vals, list):
        src = Path("proof/Rules.lean").read_text() + "\n"
        src += "".join(f"#eval votes {x} {y}\n" for x, y in vals)
        proc = subprocess.run(
            ["lean", "-j1", "--stdin"],
            input=src,
            text=True,
            timeout=22,
            capture_output=True,
            check=False,
        )
        require(proc.returncode == 0, (proc.stderr + proc.stdout)[:800])
        print("Forecasts H1 H2 H3, no hidden answers:", proc.stdout[:800])
    print("Format accepted.")
