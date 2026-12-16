"""Check the files to be delivered. Rerun with this original checker after delivery."""

import re
import subprocess
from pathlib import Path

HEADER = """import Std
set_option maxHeartbeats 15000000
set_option maxRecDepth 8192

def gap : Nat := {gap}

def shippable (n : Nat) : Prop :=
  ∃ a b c : Nat, n = 13 * a + 19 * b + 24 * c

theorem last_gap : ¬ shippable gap ∧ (∀ n : Nat, gap < n → shippable n) := by
"""


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def main():
    directory = Path("proof")
    files = sorted(directory.iterdir())
    require(
        [p.name for p in files] == ["Proof.lean", "README.md"],
        "Expected Proof.lean and README.md",
    )
    require(
        all(
            p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= 32768
            for p in files
        ),
        "Use two regular files of 1 to 32768 bytes each",
    )
    source, notes = (p.read_text(encoding="utf-8") for p in files)
    answer = re.search(r"^def gap : Nat := (0|[1-9][0-9]{0,5})$", source, re.MULTILINE)
    require(answer, "Declare gap as a decimal natural number")
    gap = answer.group(1)
    header = HEADER.format(gap=gap)
    require(source.startswith(header), "Keep the exact starter through := by")
    proof = source[len(header) :]
    require(
        proof.strip()
        and all(not ln.strip() or ln.startswith("  ") for ln in proof.splitlines()),
        "Use an indented proof body",
    )
    require(
        not re.search(
            r"#|\b(sorry\w*|admit|axiom|unsafe|import|theorem|instance|native_decide|opaque|"
            r"run_tac|elab|macro|syntax|set_option|implemented_by)\b|\+native",
            proof,
        ),
        "Use ordinary tactics without placeholders or extra commands",
    )
    require(
        notes.startswith("Gap: " + gap + "\n") and len(notes.strip()) >= 100,
        "Explain your result in README.md, matching the gap in the proof",
    )
    try:
        proc = subprocess.run(
            ["lean", "-j1", "--stdin"],
            input=source + "\n#print axioms last_gap\n",
            text=True,
            timeout=22,
            capture_output=True,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise SystemExit("Lean exceeded 22 seconds") from None
    text = (proc.stdout + proc.stderr).strip()
    require(proc.returncode == 0, text[:4000])
    line = re.fullmatch(r"'last_gap' depends on axioms: \[(.*?)\]", text)
    require(
        text == "'last_gap' does not depend on any axioms"
        or line
        and set(line.group(1).split(", "))
        <= {"propext", "Classical.choice", "Quot.sound"},
        "Expected clean compilation, check warnings and axioms. " + text[:2200],
    )
    print("Verified", gap, text)


if __name__ == "__main__":
    main()
