"""Supplement G14 with matched exposure and a conservative scoped rule."""
from collections import Counter
from pathlib import Path
import json
from panels import PANELS, EVIDENCE, counts, digest, grid, outcome, rng, save, world
import sufficiency as old

ARMS = ("end", "fit", "margin", "groups", "stable", "fresh", "all", "confirm2", "confirm3")
MODES = ("fixed", "split")


def confirm(facts, minimum):
    if minimum not in (2, 3) or len(facts) > 8:
        raise ValueError("bounds")
    if not facts:
        return None
    size = len(facts[0][1])
    if not 2 <= size <= 4 or any(
        len(row) != size or any(type(x) is not int or not 0 <= x <= 10**6 for x in (*row, y))
        for _, row, y in facts
    ):
        raise ValueError("invalid projection")
    for h in range(size):
        if any(row[h] != y for _, row, y in facts):
            continue
        if all(len({g for g, row, y in facts if row[r] != y}) >= minimum
               for r in range(size) if h != r):
            return h
    return None


def select(rows, menu, facts):
    best = old.rank(facts, len(rows[0]))
    active = [h for e, h in best if e <= best[1][0]]

    def splits(j):
        freq = Counter(rows[j][h] for h in active)
        return -sum(k * k for k in freq.values())

    return max(menu, key=splits)


def trajectory(rows, groups, tape, mode):
    if len(rows) != 8 or any(len(row) != 4 for row in rows) or len(groups) != 8:
        raise ValueError("bad menu")
    menu, facts, path, frozen = list(range(8)), [], [], []
    verdict = {}
    for step in range(1, 9):
        j = menu[0] if mode == "fixed" else select(rows, menu, facts)
        menu.remove(j)
        frozen.append((j, groups[j], rows[j]))
        y = tape[j]
        facts.append((*frozen[-1][1:], y))
        prior = path[-1] if path else None
        row = old.extend(facts, 4, step, False, prior and prior.choice, prior.streak if prior else 0)
        path.append(row)
        for k in (2, 3):
            h = confirm(facts, k)
            if h is not None:
                verdict.setdefault(f"confirm{k}", (step, h))
    for arm in ARMS:
        if arm.startswith("confirm"):
            verdict.setdefault(arm, (8, None))
        else:
            at, h = old.stop(path, arm, strict=arm == "stable")
            verdict[arm] = (at.observations, h)
    return verdict, digest([frozen, facts])


def panel(name):
    result = {}
    for cell, flags in grid():
        for mode in MODES:
            paths, hashes = [], []
            for i in range(32):
                key = ("stop", name, cell, i)
                rows, groups, tape, truth = world(key, flags)
                verdict, pin = trajectory(rows, groups, tape, mode)
                hashes.append(pin)
                paths.append({k: (s, outcome(h, truth)) for k, (s, h) in verdict.items()})
            if len(set(hashes)) != 32:
                raise ValueError("duplicate paths")
            item = {"history": digest(hashes), "arms": {}}
            for arm in ARMS:
                answers = [p[arm] for p in paths]
                kept = [i for i, (_, c) in enumerate(answers) if c != "A"]
                common = min(len(kept), sum(p["end"][1] != "A" for p in paths))
                order = list(range(32))
                rng("exposure", name, cell, mode).shuffle(order)

                def matched(a):
                    return "".join(paths[i][a][1] for i in order if paths[i][a][1] != "A")[:common]

                codes = "".join(c for _, c in answers)
                item["arms"][arm] = {
                    "outcome": codes, "steps": "".join(str(s) for s, _ in answers),
                    "matched": [matched(arm), matched("end")],
                    "counts": counts(codes), "cost": sum(s for s, _ in answers),
                    "premature": sum(s < 8 and c == "W" for s, c in answers),
                    "fixed": sum(c == "W" and p["end"][1] == "C" for (_, c), p in zip(answers, paths)),
                    "damaged": sum(c == "C" and p["end"][1] == "W" for (_, c), p in zip(answers, paths)),
                }
            result[cell + "-" + mode] = item
    return result


def qualifies(rows, arm):
    for mode in MODES:
        codes = "".join(v["arms"][arm]["outcome"] for k, v in rows.items()
                        if k[2] == "0" and k.endswith(mode))
        n = counts(codes)
        if n["C"] + n["W"] < 32 or 100 * n["C"] <= 93 * (n["C"] + n["W"]):
            return False
    return True


def study():
    calibration = panel("calibration")
    chosen = next((k for k in ARMS[-2:] if qualifies(calibration, k)), None)
    lock = digest([calibration, chosen, ARMS])
    panels = {PANELS[0]: calibration, **{name: panel(name) for name in PANELS[1:]}}
    return {"selected": chosen, "calibrationDigest": lock,
            "qualified": bool(chosen and all(qualifies(v, chosen) for v in panels.values())),
            "panels": panels}


if __name__ == "__main__":
    prior = EVIDENCE / "glm-evidence-stopping-20261214.json"
    archived = json.loads(prior.read_bytes())
    if archived["choice"]["kept"]["always"] != "margin" or len(archived["paths"]["path13"]) != 62:
        raise ValueError("archive drift")
    save("stop", study(), Path(__file__), Path(old.__file__), prior)
