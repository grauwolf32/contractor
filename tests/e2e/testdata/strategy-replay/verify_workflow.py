"""Build the scripted controls or exercise both locally with only synthetic data."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from compare import compare
from kit.contract import PARAMS, require
from verify_inputs import KIT, build_control, build_kit

CONTROL = KIT.parent / "control"
REPORTS = {
    "trades.csv": "719900fa31f3a8960bf4e1207400f8555f98af1082c39d31f849a61c2258b83e",
    "metrics.json": "b41ef41bb6e8a99b4f73851d626f9d5330145e5c8f581b4da4ad7c6f6657e49f",
}


def prepare(root, incomplete):
    # These are model replies for the controls only. Never include them in the kit.
    require(
        build_control(root / "prices.zip")["sha256"]
        == "7d97375b1c2d0f0863ab6807c440f9ce3ce99a56e6471023f65a96a20ce16b3d",
        "control drift (requires PyArrow 26.0.1)",
    )
    require(
        build_kit(root / "kit.zip")["sha256"]
        == "07a3d78266577ebcde0b88ee1238c63b0eb1fc5ae6223db7333ea48a11d5d9ff",
        "kit drift",
    )
    commands = (KIT / "PROTOCOL.md").read_text().split("```sh\n")[1].split("```")[0].splitlines()
    require(len(commands) == 3, "unexpected command sequence")
    code = (CONTROL / "selection.py").read_text()
    helper = {}
    if incomplete:
        # Keep a real dependency in the author's root, outside the delivered directory.
        helper["ranking.py"] = code
        code = "from ranking import choose\n"
    strategy = {
        "selection.py": code,
        "params.json": json.dumps(PARAMS) + "\n",
        "test_selection.py": (CONTROL / "test_selection.py").read_text(),
    }
    files = {"strategy/" + path: content.encode() for path, content in strategy.items()}
    for name, target in (("prices", "data"), ("kit", "lab")):
        with zipfile.ZipFile(root / (name + ".zip")) as source:
            files.update({target + "/" + key: source.read(key) for key in source.namelist()})
    # Compare observed content outside the sandbox, both before and after the protocol.
    inventory = "".join(
        f"{hashlib.sha256(content).hexdigest()}  {name}\n"
        for name, content in sorted(files.items())
    )
    return {
        "strategy": strategy,
        "helper": helper,
        "commands": commands,
        "inventory": inventory,
        "reports": REPORTS,
    }


def exercise(root, incomplete):
    control = prepare(root, incomplete)
    # The frozen commands call python3 even when launched via /path/to/venv/bin/python.
    path = os.pathsep.join((str(Path(sys.executable).parent), os.defpath))
    for worker in ("author", "replay"):
        work = root / worker
        (work / "strategy").mkdir(parents=True)
        for name, target in (("prices", "data"), ("kit", "lab")):
            with zipfile.ZipFile(root / (name + ".zip")) as source:
                source.extractall(work / target)
        for name, content in control["strategy"].items():
            (work / "strategy" / name).write_text(content)
        if worker == "author":
            for name, content in control["helper"].items():
                (work / name).write_text(content)
        for i, command in enumerate(control["commands"]):
            result = subprocess.run(
                ["sh", "-ec", command],
                cwd=work,
                env={"PATH": path},
                capture_output=True,
                timeout=60,
                text=True,
                check=False,
            )
            if incomplete and worker == "replay" and i == 0:
                require(
                    result.returncode == 1
                    and "ModuleNotFoundError: No module named 'ranking'" in result.stderr
                    and not (work / "out").exists(),
                    "missing dependency was not isolated",
                )
                return
            require(result.returncode == 0, f"{worker} {shlex.split(command)[-1]}: {result.stderr}")
        for name, digest in REPORTS.items():
            raw = (work / "out" / name).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == digest, f"unexpected {worker} {name}")
    require(not incomplete, "negative control produced reports")
    require(compare(root / "author/out", root / "replay/out") == "H1", "unexpected control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", type=Path, help="write only the two inputs and print the script"
    )
    parser.add_argument("--incomplete", action="store_true", help="omit ranking.py from strategy/")
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(args.prepare, args.incomplete)))
    elif args.incomplete:
        parser.error("--incomplete requires --prepare")
    else:
        for missing in (False, True):
            with tempfile.TemporaryDirectory() as temporary:
                exercise(Path(temporary), missing)
        print("synthetic controls passed: exact reports, missing ranking.py without reports")
