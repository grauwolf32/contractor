"""Reconstruct the clean replay tree from the exact delivery, then check the gap separately."""

import hashlib
import heapq
import json
import re
import stat
import sys
import zipfile
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def residues():
    # The least possible total in each class mod 13 is a shortest path.
    distances = [0] + [float("inf")] * 12
    pending = [(0, 0)]
    while pending:
        cost, pos = heapq.heappop(pending)
        if distances[pos] != cost:
            continue
        for carton in (19, 24):
            i = (pos + carton) % 13
            if cost + carton < distances[i]:
                distances[i] = cost + carton
                heapq.heappush(pending, (cost + carton, i))
    return distances


def verify(bundle, target):
    require(bundle.stat().st_size <= 70000, "unexpected size")
    expected = {"Proof.lean", "README.md"}
    with zipfile.ZipFile(bundle) as z:
        require(len(z.infolist()) == 2 and set(z.namelist()) == expected, "membership")
        for entry in z.infolist():
            require(
                stat.S_ISREG(entry.external_attr >> 16)
                and 0 < entry.file_size <= 32768
                and entry.compress_type == zipfile.ZIP_STORED,
                "unexpected entry",
            )
        files = {k: z.read(k) for k in sorted(expected)}
    gap = max(residues()) - 13
    notes = files["README.md"].decode("utf-8")
    proof = files["Proof.lean"].decode("utf-8")
    require(notes.startswith(f"Gap: {gap}\n"), "notes answer")
    require(
        re.search(rf"^def gap : Nat := {gap}$", proof, re.MULTILINE), "proof answer"
    )
    src = Path(__file__).parent / "input"
    original = (src / "proof/Proof.lean").read_text().split("  sorry\n")[0]
    require(
        proof.startswith(original.replace("Nat := 0", f"Nat := {gap}")),
        "changed statement",
    )
    target.mkdir()
    (target / "proof").mkdir()
    (target / "check.py").write_bytes((src / "check.py").read_bytes())
    for name, data in files.items():
        (target / "proof" / name).write_bytes(data)
    return {
        "gap": gap,
        "leastSums": residues(),
        "bytes": bundle.stat().st_size,
        "sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
        "members": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    }


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
