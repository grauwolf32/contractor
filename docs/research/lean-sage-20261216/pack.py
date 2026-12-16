"""Make the fixed offline G50 project from a pinned, unmodified miniF2F checkout."""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
REVISION = "5746b7d6c47855ce1294bed87329618ff7f1bc31"
REPO = "https://github.com/yangky11/miniF2F-lean4"
PROBLEMS = (
    "imo_1984_p2",
    "induction_divisibility_3div2tooddnp1",
    "induction_divisibility_3divnto3m2n",
    "induction_divisibility_9div10tonm1",
    "numbertheory_sqmod3in01d",
    "numbertheory_sqmod4in01d",
)


def make(repo, dest):
    def original(path):
        return subprocess.check_output(
            ["git", "-C", repo, "show", f"{REVISION}:{path}"], timeout=10
        )

    files = {"Problems/LICENSE": original("LICENSE")}
    index = {}
    for name in PROBLEMS:
        path = f"MiniF2F/Valid/{name}.lean"
        raw = original(path)
        _, sep, tail = raw.decode().strip().partition("theorem ")
        if (
            not sep
            or not tail.startswith(name + " ")
            or not tail.endswith(" := by sorry")
        ):
            raise ValueError(path)
        text = (
            ("theorem " + tail.removesuffix(" sorry"))
            .replace("ℤ", "Int")
            .replace("ℕ", "Nat")
        )
        if "sorry" in text or text.count("theorem ") != 1:
            raise ValueError(path)
        files[f"Problems/{name}.txt"] = (text + "\n").encode()
        index[name] = {
            "source": f"{REPO}/blob/{REVISION}/{path}",
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    files["Problems/index.json"] = json.dumps(index, indent=2).encode()
    for path in ("check.py", "calculator.py"):
        files[path] = (HERE / path).read_bytes()
    with zipfile.ZipFile(dest, "x") as archive:
        for path, data in sorted(files.items()):
            info = zipfile.ZipInfo(path)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)


if __name__ == "__main__":
    make(*sys.argv[1:])
