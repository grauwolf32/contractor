"""Independent, single predeclared follow-up to the failed early gates."""
from pathlib import Path
from panels import PANELS, counts, digest, grid, outcome, save, world
import stopping_transfer as trial


def run():
    output = {}
    for panel in PANELS:
        result = {}
        for cell, flags in grid():
            for mode in trial.MODES:
                full, early, pins = [], [], []
                for i in range(32):
                    rows, groups, tape, truth = world(("coverage-v1", panel, cell, i), flags)
                    path, pin = trial.trajectory(rows, groups, tape, mode)
                    pins.append(pin)
                    early.append(outcome(path["confirm2"][1], truth))
                    chosen = trial.confirm(list(zip(groups, rows, tape)), 2)
                    full.append(outcome(chosen, truth))
                result[cell + "-" + mode] = {
                    "pathDigest": digest(pins),
                    "arms": {"complete": {"outcome": "".join(full), "counts": counts(full)},
                             "early": {"outcome": "".join(early), "counts": counts(early)}},
                }
        output[panel] = result
    return {"calibration": digest(output["calibration"]), "panels": output,
            "qualified": all(trial.qualifies(panel, "complete") for panel in output.values())}


if __name__ == "__main__":
    report = run()
    print(report["qualified"], report["calibration"])
    for panel, cells in report["panels"].items():
        for arm in ("early", "complete"):
            print(panel, arm, [counts("".join(v["arms"][arm]["outcome"] for k, v in cells.items()
                                     if k[2] == str(noise) and k.endswith("split"))) for noise in (0, 1)])
    save("coverage", report, Path(__file__), Path(trial.__file__), Path(trial.old.__file__))
