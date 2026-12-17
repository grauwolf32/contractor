"""Offline smoke test for the approved math environment. Run in the sandbox only."""

import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def run(*argv):
    return subprocess.check_output(argv, timeout=15, text=True).strip()


def main():
    check(os.getuid() != 0, "workload must run unprivileged")
    check({n.name for n in Path("/sys/class/net").iterdir()} == {"lo"}, "unexpected network")
    check(sys.version_info[:2] == (3, 13), "unexpected Python")
    # Runtime deliberately discards image ENV. Set thread bounds before imports.
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import scipy.linalg
    from sklearn.linear_model import LinearRegression
    from threadpoolctl import threadpool_info

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    df = pd.read_parquet("input.parquet", engine="pyarrow")
    check(df.to_dict("list") == {"x": list(range(6)), "y": [2, 5, 8, 11, 14, 17]}, "input")
    df.to_parquet("output.parquet", engine="pyarrow", index=False)
    pd.testing.assert_frame_equal(df, pd.read_parquet("output.parquet", engine="pyarrow"))
    check(scipy.linalg.norm([3, 4]) == 5, "invalid norm")
    train, test = df.iloc[:4], df.iloc[4:]
    fit = LinearRegression(n_jobs=1).fit(train[["x"]], train["y"])
    predicted = fit.predict(test[["x"]])
    np.testing.assert_allclose(predicted, test["y"], rtol=0, atol=1e-10)
    pools = threadpool_info()
    check(pools and all(p["num_threads"] == 1 for p in pools), "unexpected thread pool")
    Path("Smoke.lean").write_text("import Std\nexample : 2 + 3 = 5 := by decide\n")
    run("lean", "-j1", "Smoke.lean")
    sage = run("sage", "-python", "-c", "from sage.all import ZZ; print(ZZ(17)**2)")
    check(sage == "289", "Sage integer calculation")
    lock = Path("/opt/contractor/math-requirements.txt").read_text().splitlines()
    packages = {}
    for line in lock:
        if line.startswith("#"):
            continue
        name, expected = line.split()[0].split("==")
        packages[name] = version(name)
        check(packages[name] == expected, name)
    report = {
        "python": sys.version.split()[0],
        "versions": packages,
        "prediction": predicted.tolist(),
        "sage": run("sage", "--version"),
        "lean": run("lean", "--version"),
        "memory_peak_bytes": int(Path("/sys/fs/cgroup/memory.peak").read_text()),
    }
    Path("report.json").write_text(
        json.dumps({"rows": len(df), "predicted": predicted.round(8).tolist()})
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
