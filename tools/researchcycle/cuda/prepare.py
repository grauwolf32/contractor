"""Prepare immutable numerical panels locally. No archive modules are imported."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from panels import CASE_BYTES, CHECK_BYTES, MODEL_BYTES, digest, require, save_json
from sampling import DEVELOP, TRANSFER, project

LOCKS = {
    "lock36.json": "708270d9586cd7baade6dd14c7058f47494c934d6612c75ef0e0d2cd25b7329f",
    "lock39.json": "fa27e50bc77657ad74555a37aeeaa2da84dba9ce40b0b51097a0970b87385d3c",
}


def models(root):
    fitted = []
    for name, key in LOCKS.items():
        data = (root / name).read_bytes()
        require(digest(data) == key, f"wrong fitted model {name}")
        model = json.loads(data)["model"]
        if name == "lock36.json":
            fitted.extend([model["hidden"], model["other"]])
        else:
            fitted.append(model)
    raw = bytearray()
    for model, size in zip(fitted, (121, 121, 160), strict=True):
        for field in ("center", "scale", "coef", "bias"):
            v = np.asarray(model[field], dtype="<f8")
            require(
                v.size == (1 if field == "bias" else size) and np.isfinite(v).all(),
                field,
            )
            raw.extend(v.tobytes())
    require(len(raw) == MODEL_BYTES, "invalid models")
    return bytes(raw)


def checked(path, expected, *fields):
    require(path.stat().st_size <= 8 << 20, "oversized input")
    raw = path.read_bytes()
    require(digest(raw) == expected, f"checksum mismatch {path.name}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        return tuple(arrays[k] for k in fields)


def encode(name, seed, table, truth, label, priority, seq, hold, m):
    n = table.shape[1]
    require(n in (512, 729) and 2 <= m <= 10, "geometry")
    seed_rank = int.from_bytes(
        hashlib.sha256((name + "X39").encode()).digest()[:8], "big"
    )
    random = np.random.default_rng(seed_rank).random((4, 8, 128))
    ranks = random.argsort(-1, kind="stable").argsort(-1)
    raw = bytearray()
    for values, shape, dtype, limit in (
        ([seed], (1,), "<u8", 2**63),
        ([n, m], (2,), "<i4", 730),
        (table, (32, n), "u1", m),
        (truth, (4, 128, n), "u1", m),
        (label, (128,), "u1", 49),
        (priority, (128,), "u1", 128),
        (seq[:, :32], (128, 32), "<i2", n),
        (hold, (128, 8), "<i2", n),
        (ranks, (4, 8, 128), "u1", 128),
    ):
        a = np.asarray(values)
        require(
            a.shape == shape
            and a.dtype.kind in "iu"
            and a.min() >= 0
            and int(a.max()) < limit,
            f"invalid array {shape}",
        )
        if shape in ((32, n), (4, 128, n)):
            a = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, 729 - n)])
        raw.extend(a.astype(dtype).tobytes())
    require(len(raw) == CASE_BYTES, "case alignment")
    return bytes(raw)


def oracle(root, panel, name, hashes):
    def stage(part, *keys):
        rel = f"{panel}/{part}/{name}"
        return checked(root / rel, hashes[rel], *keys)

    raw, pool = stage("draft", "raw", "pool")
    (trace,) = stage("prefix", "trace")
    events, state, gap = stage("public39", "event", "x", "gap")
    (first,) = stage("middle", "event")
    (second,) = stage("events", "event")
    decision, score = stage("decisions39", "y", "score")
    start = np.stack((raw[..., :32, 1], raw[..., 32:, 1], raw[..., 32:, 2] == 1), -1)
    simple = np.stack((first[..., 2, :], second[..., 5, :]), -2)
    rank = np.concatenate((state[..., :2], gap[..., None]), -1)
    parts = (start, pool, trace, events[0], events[1], simple, rank, decision)
    fields = np.concatenate([a.reshape(4096, -1) for a in parts], axis=1)
    require(fields.shape == (4096, 278) and np.isfinite(score).all(), "oracle")
    rows = np.zeros(
        4096, dtype=[("fields", "<i2", 278), ("pad", "<i2", 2), ("score", "<f8", 5)]
    )
    rows["fields"] = fields
    rows["score"] = score.reshape(4096, 5)
    require(rows.nbytes == CHECK_BYTES, "reference layout")
    return rows.tobytes()


def archived(root, panel, per_family, checks):
    require(panel in ("pilot39", "cal39", "test39"), "unsupported source")
    require(not checks or panel != "cal39", "calibration has no Flow oracle")
    hashes = {}
    if checks:
        for part in ("draft", "prefix", "middle", "events", "public39", "decisions39"):
            for line in (root / panel / f"{part}.sha256").read_text().splitlines():
                sha, name = line.split()
                hashes[name] = sha
    with (root / panel / "seeds.csv").open() as stream:
        records = list(csv.DictReader(stream))
    for row in records:
        i = int(row["project"])
        if i >= per_family:
            continue
        name = f"{row['family']}-{i:03}.npz"
        require(row["path"] == f"{panel}/data/{name}" and "/" not in name, "input path")
        values = checked(
            root / row["path"],
            row["sha256"],
            "seed",
            "tab",
            "truth",
            "h",
            "priority",
            "seq",
            "hold",
            "m",
        )
        seed = int(values[0])
        require(seed == int(row["seed"]), "seed")
        payload = encode(name, seed, *values[1:-1], int(values[-1]))
        ref = oracle(root, panel, name, hashes) if checks else None
        yield row["family"], seed, payload, ref


def fresh(mode, series, count):
    require(mode in ("develop", "transfer") and 1 <= series <= 1000000, "fresh series")
    for family in DEVELOP if mode == "develop" else TRANSFER:
        idx = (DEVELOP + TRANSFER).index(family)
        for i in range(count):
            seed = 400000000000 + series * 100000 + idx * 10000 + i
            name = f"{family}-{i:03}.npz"
            yield family, seed, encode(name, seed, *project(family, seed)), None


def write(root, out, mode, count, items):
    fitted = models(root)
    out.mkdir(parents=True, exist_ok=False)
    (out / "models.bin").write_bytes(fitted)
    records = []
    for i, (family, seed, data, ref) in enumerate(items):
        require(i < count * 4, "unexpected size")
        (out / f"{i}.bin").write_bytes(data)
        if ref is not None:
            (out / f"{i}.oracle").write_bytes(ref)
        records.append(
            {
                "family": family,
                "seed": seed,
                "sha256": digest(data),
                "table": digest(data[16 : 16 + 32 * 729]),
                "oracle": digest(ref) if ref else None,
            }
        )
    require(len(records) == 4 * count, "missing projects")
    save_json(
        out / "manifest.json",
        {
            "format": "cycles-1",
            "source": mode,
            "models": digest(fitted),
            "projects": records,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--source",
        choices=("pilot39", "cal39", "test39", "develop", "transfer"),
        default="pilot39",
    )
    parser.add_argument(
        "--series", type=int, help="unique set of project seeds, 1..1000000"
    )
    parser.add_argument("--per-family", type=int, default=1)
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()
    require(1 <= args.per_family <= 1024, "per-family limit")
    if args.source in ("develop", "transfer"):
        require(
            not args.oracle and args.series is not None,
            "fresh input requires --series, no oracle",
        )
        items = fresh(args.source, args.series, args.per_family)
    else:
        require(args.series is None, "--series is only for fresh input")
        items = archived(args.archive, args.source, args.per_family, args.oracle)
    write(args.archive, args.out, args.source, args.per_family, items)


if __name__ == "__main__":
    main()
