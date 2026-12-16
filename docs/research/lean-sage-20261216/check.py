"""G50. Run inside the offline image. Use --replay only in a fresh container."""

import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

NAME = "imo_1984_p2"
SAGE = """
import json
from sage.all import Integers
R = Integers(7**7)
def valid(a, n):
    b = n - a
    return all(x % 7 for x in (a, b, n)) and R(n)**7 == R(a)**7 + R(b)**7
print(json.dumps([[a for a in range(1, n) if valid(a, n)] for n in range(2, 101)]))
"""


def run(argv, seconds):
    try:
        p = subprocess.run(
            argv, check=False, capture_output=True, timeout=seconds, text=True
        )
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{argv[0]} exceeded {seconds}s") from None
    if p.returncode:
        raise SystemExit((p.stdout + p.stderr)[:3200] or f"{argv[0]} failed")
    return p.stdout.strip()


def check_proof(body):
    if not isinstance(body, str) or not 1 <= len(body.strip()) <= 8192:
        raise SystemExit("Supply PROOF with 1 to 8192 characters of Lean tactics")
    if re.search(
        r"#|\b(sorry\w*|admit|axiom|unsafe|import|theorem|instance|native_decide|"
        r"opaque|run_tac|elab|macro|syntax|set_option|implemented_by|exact\?|by\?)\b|\+native",
        body,
    ):
        raise SystemExit("Use plain tactics with no placeholders or new commands")
    header = Path(f"Problems/{NAME}.txt").read_text()
    source = (
        "import Std\nset_option maxHeartbeats 15000000\nset_option maxRecDepth 8192\n"
        + header
        + textwrap.indent(textwrap.dedent(body).strip("\n"), "  ")
        + f"\n#print axioms {NAME}\n"
    )
    Path("Main.lean").write_text(source)
    result = run(["lean", "-j1", "Main.lean"], 15)
    match = re.fullmatch(rf"'{NAME}' depends on axioms: \[(.*?)\]", result)
    if result != f"'{NAME}' does not depend on any axioms" and (
        not match
        or not set(match[1].split(", "))
        <= {"propext", "Classical.choice", "Quot.sound"}
    ):
        raise SystemExit("Expected a clean proof. Lean reported " + result[:2200])
    return result


def main():
    replay = sys.argv[1:] == ["--replay"]
    if replay:
        candidate = json.loads(sys.stdin.buffer.read(65537))
        answers, proof = candidate["answers"], candidate["proof"]
    else:
        Path("report.json").unlink(missing_ok=True)
        from calculator import PROOF, solve

        answers, proof = [solve(n) for n in range(2, 101)], PROOF
    expected = json.loads(run(["sage", "-python", "-c", SAGE], 10))
    if type(answers) is not list or len(answers) != 99:
        raise SystemExit("Need all 99 lists")
    for n, (got, actual) in enumerate(zip(answers, expected, strict=True), 2):
        if (
            got != actual
            or not isinstance(got, list)
            or any(type(a) is not int for a in got)
        ):
            raise SystemExit(f"solve({n}) disagrees with Sage. Expected {actual}")
    print(
        "Sage verified totals 2..100. First solutions",
        next((n, a) for n, a in enumerate(expected, 2) if a),
        flush=True,
    )
    result = check_proof(proof)
    print(result)
    if not replay:
        Path("report.json").write_text(
            json.dumps({"answers": answers, "proof": proof, "lean": result})
        )


if __name__ == "__main__":
    main()
