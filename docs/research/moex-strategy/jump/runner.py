"""One disposable rootless container per cutoff. No host files enter the container."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import selectors
import stat
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from kit.contract import require, unique_object

IMAGE = "localhost/contractor-math-data@sha256:43c71211319363068d29ed5c9ba032bb145cae2a45eb5fe70b138ba646ea1ed5"
FILES = {"features.py", "test_features.py", "proposal.json"}
MAX_SOURCE = 65536
MAX_OUTPUT = 131072
MAX_INPUT = 1 << 20
FEATURE_RUNNER = """import sys,json
packet=json.load(sys.stdin)
scope={"__name__":"features"}
exec(compile(packet["source"],"features.py","exec"),scope)
print(json.dumps(scope["features"](packet["window"],packet["parameters"]),allow_nan=False))
"""


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def decode(raw):
    def invalid(_):
        raise ValueError("nonfinite JSON")

    return json.loads(
        raw.decode("utf-8"), object_pairs_hook=unique_object, parse_constant=invalid
    )


def accept(raw):
    require(0 < len(raw) <= MAX_SOURCE * 2, "source archive bound")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries = z.infolist()
        require(
            len(entries) == 3 and set(z.namelist()) == FILES, "expected three files"
        )
        require(
            all(
                0 < x.file_size <= MAX_SOURCE
                and stat.S_IFMT(x.external_attr >> 16) in (0, stat.S_IFREG)
                and not x.flag_bits & 1
                for x in entries
            ),
            "candidate file bounds",
        )
        files = {name: z.read(name) for name in sorted(FILES)}
    require(sum(map(len, files.values())) <= MAX_SOURCE, "candidate bytes")
    for data in files.values():
        require(data.decode().strip() and b"\x00" not in data, "empty or binary file")
    p = decode(files["proposal.json"])
    texts = {"hypothesis", "mechanism", "scope", "contrast", "falsifier"}
    require(
        isinstance(p, dict) and set(p) == texts | {"components", "joint", "parameters"},
        "proposal fields",
    )
    require(
        isinstance(p["components"], list)
        and 2 <= len(p["components"]) <= 4
        and isinstance(p["joint"], list)
        and len(p["joint"]) <= 2,
        "feature count",
    )
    for s in [*(p[k] for k in texts), *p["components"], *p["joint"]]:
        require(type(s) is str and s.strip() and len(s) <= 1024, "proposal text")
    require(len(set(p["components"])) == len(p["components"]), "duplicate definition")
    require(
        isinstance(p["parameters"], dict) and len(encode(p["parameters"])) <= 4096,
        "parameters",
    )
    return {
        "digest": sha(raw),
        "files": {k: sha(v) for k, v in files.items()},
        "source": files["features.py"].decode(),
        "proposal": p,
    }


def validate_matrix(panel, result, width):
    require(
        type(result) is dict and panel and set(result) == set(panel),
        "missing or unknown symbol",
    )
    for row in result.values():
        require(
            type(row) is list
            and len(row) == width
            and all(
                type(x) in (int, float) and abs(x) <= 1e12 and math.isfinite(x)
                for x in row
            ),
            "bad feature matrix",
        )
    return {s: list(map(float, result[s])) for s in sorted(result)}


def invoke(code, packet, *, deadline=30):
    """The program is a fixed wrapper. Candidate text is data on stdin only."""
    data = encode(packet)
    require(len(data) <= MAX_INPUT and 0 < deadline <= 60, "command budget")
    name = "jump-" + uuid.uuid4().hex
    cmd = [
        "podman",
        "run",
        "--name",
        name,
        "--pull=never",
        "--rm",
        "--network=none",
        "--http-proxy=false",
        "--read-only",
        "--read-only-tmpfs=false",
        "--log-driver=none",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=32m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--cpus=1",
        "--memory=1g",
        "--memory-swap=1g",
        "--ulimit=nofile=128:128",
        "--user=65534:65534",
        "--workdir=/tmp",
        "--env=OPENBLAS_NUM_THREADS=1",
        "--env=OMP_NUM_THREADS=1",
        "--env=MKL_NUM_THREADS=1",
        "--timeout",
        str(deadline),
        "-i",
        "--entrypoint=/usr/local/bin/python3",
        IMAGE,
        "-I",
        "-B",
        "-c",
        code,
    ]
    stop = time.monotonic() + deadline + 5
    with tempfile.TemporaryFile() as f, selectors.DefaultSelector() as sel:
        f.write(data)
        f.seek(0)
        proc = subprocess.Popen(
            cmd, stdin=f, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        try:
            sel.register(proc.stdout, selectors.EVENT_READ)
            result = bytearray()
            while True:
                if not sel.select(max(0, stop - time.monotonic())):
                    raise TimeoutError("offline calculation")
                part = os.read(proc.stdout.fileno(), 8192)
                if not part:
                    break
                result.extend(part)
                require(len(result) <= MAX_OUTPUT, "calculator output bound")
            require(
                proc.wait(timeout=max(0, stop - time.monotonic())) == 0,
                "offline calculation failed",
            )
            return decode(bytes(result))
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
                subprocess.run(
                    ["podman", "rm", "--ignore", "--force", name],
                    timeout=20,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )


class Offline:
    def __init__(self):
        rootless = subprocess.check_output(
            ["podman", "info", "--format", "{{.Host.Security.Rootless}}"], timeout=20
        )
        require(rootless.strip() == b"true", "rootless Podman required")
        self.calls = 0
        self.end = time.monotonic() + 14400

    def run(self, program, packet):
        require(
            self.calls < 1024 and time.monotonic() < self.end,
            "evaluation budget exhausted",
        )
        self.calls += 1
        return invoke(program, packet)

    def features(self, candidate, window):
        p = candidate["proposal"]
        result = self.run(
            FEATURE_RUNNER,
            {
                "window": window,
                "parameters": p["parameters"],
                "source": candidate["source"],
            },
        )
        return validate_matrix(window, result, len(p["components"]) + len(p["joint"]))

    def estimate(self, packet):
        # The trusted fit has completed training labels and validated numeric
        # features, never an author's Python, model object or evaluation label.
        return self.run(Path(__file__).with_name("model.py").read_text(), packet)
