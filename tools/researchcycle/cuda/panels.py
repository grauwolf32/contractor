"""Small, bounded interface shared by the standalone CPU and CUDA programs."""

import hashlib
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path

CASE_BYTES = 411184
CHECK_BYTES = 600 * 4096
MODEL_BYTES = 9672
ENV = ("L0", "L50", "L80", "H0", "H50", "H80", "Blind", "Known")
BASE = (0, 2, 0, 0, 0, 0, 31)
FLOW = (0, 2, 0, 1, 1, 1, 20)
SIMPLE = (0, 2, 1, 0, 0, 0, 31)
REFERENCE = (BASE, FLOW, SIMPLE)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def save_json(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = temp.name
        try:
            temp.write(canonical(obj))
            temp.flush()
            os.fsync(temp.fileno())
            os.link(name, path)
        finally:
            os.unlink(name)


def read_json(path, limit=4 << 20):
    require(path.stat().st_size <= limit, "oversized JSON")
    raw = path.read_bytes()
    obj = json.loads(raw)
    require(canonical(obj) == raw, "noncanonical JSON")
    return obj


def checked_bytes(path, size, sha):
    require(path.stat().st_size == size, f"invalid length {path.name}")
    data = path.read_bytes()
    require(digest(data) == sha, f"invalid digest {path.name}")
    return data


class Panel:
    def __init__(self, path):
        self.path = Path(path)
        doc = read_json(self.path / "manifest.json")
        self.key = digest(canonical(doc))
        require(
            set(doc) == {"format", "models", "projects", "source"}
            and doc["format"] == "cycles-1",
            "unknown format",
        )
        self.source = doc["source"]
        require(
            self.source in ("pilot39", "cal39", "test39", "develop", "transfer"),
            "source",
        )
        require(
            doc["models"]
            == "a87437abe990f8d5fed7c9aab97138646bdfd12b8fa175aa90bfb84afab2b8cb",
            "model identity",
        )
        self.models = checked_bytes(
            self.path / "models.bin", MODEL_BYTES, doc["models"]
        )
        self.projects = doc["projects"]
        require(1 <= len(self.projects) <= 4096, "project limit")
        for p in self.projects:
            require(
                set(p) == {"family", "seed", "sha256", "table", "oracle"},
                "project keys",
            )
            require(re.fullmatch(r"[a-z0-9]{1,32}", p["family"]), "family")
            require(type(p["seed"]) is int and 0 <= p["seed"] < 2**63, "seed")
            for key in ["sha256", "table", "oracle"]:
                if key != "oracle" or p[key] is not None:
                    require(re.fullmatch("[0-9a-f]{64}", p[key]), "sha256")
        for key in ("seed", "sha256", "table"):
            require(
                len({p[key] for p in self.projects}) == len(self.projects),
                f"duplicate {key}",
            )

    def load(self, i):
        p = self.projects[i]
        raw = checked_bytes(self.path / f"{i}.bin", CASE_BYTES, p["sha256"])
        require(
            struct.unpack_from("<Q", raw)[0] == p["seed"]
            and digest(raw[16 : 16 + 32 * 729]) == p["table"],
            "case identity",
        )
        return raw

    def oracle(self, i):
        return checked_bytes(
            self.path / f"{i}.oracle", CHECK_BYTES, self.projects[i]["oracle"]
        )


def simulate(
    binary, panel, policies, consume, replay=False, pause_ms=0, min_right=None
):
    require(1 <= len(policies) <= 16384, "policy count")
    require(type(replay) is bool, "invalid replay mode")
    development = min_right is not None
    mode = 2 if development else int(replay)
    request = struct.pack("<ii", len(policies), mode) + panel.models
    request += b"".join(struct.pack("<7i", *row) for row in policies)
    if development:
        require(
            not replay and type(min_right) is bytes and len(min_right) == 129,
            "invalid development request",
        )
        request += min_right
    size = len(policies) * 32 * (2 if development else 12)
    with subprocess.Popen(
        [str(Path(binary).resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        try:
            proc.stdin.write(request)
            # Only overlap host processing with device work. The previous
            # response is fully read before another case enters the engine.
            pending = None
            for i in range(len(panel.projects)):
                if i and pause_ms:
                    time.sleep(pause_ms / 1000)
                proc.stdin.write(panel.load(i))
                proc.stdin.flush()
                if pending is not None:
                    consume(i - 1, pending, b"")
                    pending = None
                counts = proc.stdout.read(size)
                check = proc.stdout.read(CHECK_BYTES) if replay else b""
                require(
                    len(counts) == size and (not replay or len(check) == CHECK_BYTES),
                    f"incomplete simulation for basis {i}",
                )
                if replay or pause_ms or i + 1 == len(panel.projects):
                    consume(i, counts, check)
                else:
                    pending = counts
            proc.stdin.close()
            totals = None
            if development:
                length = len(policies) * len(ENV) * 16
                totals = proc.stdout.read(length)
                require(len(totals) == length, "incomplete development totals")
            require(not proc.stdout.read(1) and proc.wait() == 0, "engine failure")
            return totals
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def replay(binary, panel, pause_ms=0):
    results = []
    fields = (
        (96, "readings"),
        (104, "pool"),
        (203, "prefix"),
        (221, "repeat"),
        (239, "flow"),
        (257, "simple"),
        (266, "ranking"),
        (278, "decision"),
    )

    def verify(i, counts, trace):
        expected = panel.oracle(i)
        peak = 0.0
        labels = panel.load(i)[16 + 32 * 729 + 4 * 128 * 729 :][:128]
        for j in range(4096):
            pos = j * 600
            if trace[pos : pos + 556] != expected[pos : pos + 556]:
                for k in range(278):
                    left = struct.unpack_from("<h", trace, pos + 2 * k)[0]
                    right = struct.unpack_from("<h", expected, pos + 2 * k)[0]
                    if left != right:
                        name = next(name for end, name in fields if k < end)
                        raise ValueError(
                            f"{i=} {j=} {name} field {k} got {left} expected {right}"
                        )
            for idx, (v, ref) in enumerate(
                zip(
                    struct.unpack_from("<5d", trace, pos + 560),
                    struct.unpack_from("<5d", expected, pos + 560),
                )
            ):
                require(
                    math.isfinite(v) and abs(v - ref) < 1e-7,
                    f"{i=} {j=} score {idx} got {v} expected {ref}",
                )
                peak = max(peak, abs(v - ref))
        for arm, col in enumerate((0, 4, 5)):
            for group in range(32):
                y = [
                    struct.unpack_from(
                        "<h", expected, (group * 128 + t) * 600 + 2 * (266 + col)
                    )[0]
                    for t in range(128)
                ]
                right = sum(a == b for a, b in zip(y, labels))
                empty = y.count(-1)
                require(
                    struct.unpack_from("<3i", counts, (arm * 32 + group) * 12)
                    == (right, 128 - right - empty, empty),
                    "incorrect project counts",
                )
        results.append(peak)

    simulate(binary, panel, REFERENCE, verify, replay=True, pause_ms=pause_ms)
    return {
        "bases": len(results),
        "rows": 4096 * len(results),
        "decisions": 12 * 4096 * len(results),
        "max_score_error": max(results),
        "panel": panel.key,
    }
