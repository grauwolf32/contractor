"""Verify the frozen G14 adapter and measure the residual trigger on new projects."""
from hashlib import sha256
from pathlib import Path
import json

from panels import EVIDENCE, digest, grid, outcome, rng, save, world
from sufficiency import rank, leader

G12 = EVIDENCE / "g12-question-order-20261214.json"
G13 = EVIDENCE / "glm-revision-feedback-20261214.json"
G14 = EVIDENCE / "glm-evidence-stopping-20261214.json"


def old_menu(doc):
    # The archive has ten examples, outside the Server's eight-observation limit.
    observed = [i for i, _ in doc["training"] + doc["checks"]]
    exclude = observed + doc["hidden"]
    if len(observed) != 10 or len(doc["hidden"]) != 8 or len(set(exclude)) != 18:
        raise ValueError("history overlap")
    menu = sorted(set(range(32)) - set(exclude))
    if len(menu) != 14:
        raise ValueError("invalid input")
    return menu


def archive():
    if sha256(G13.read_bytes()).hexdigest() != "a733f83771b18acdf6ec508cb64880bf7ac1e27134cc17bb4eeb159b12632501":
        raise ValueError("G13 digest")
    docs, revised, prior = [json.loads(p.read_bytes()) for p in (G12, G13, G14)]
    original = docs["records"]
    cases = revised["formal"]["members"]
    paths = {(r["case"], r["arm"]): r for r in prior["paths"]["path13"]}
    if len(original) != 32 or sum(r["valid"] for r in original) != 31 or len(paths) != len(cases) or len(paths) != 62:
        raise ValueError("missing assignments")
    for r in cases:
        p = paths[r["case"], r["arm"]]
        menu = old_menu(docs["cases"][str(r["document"])])
        if p["doc"] != r["document"] or p["menu"] != menu or any(
            x is not None and x not in menu for x in p["picks"].values()
        ):
            raise ValueError("hidden evaluation input")
    cost = sum(r["tokens"] for r in cases)
    if cost != prior["replay"]["metadata"]["revisions"]:
        raise ValueError("missing charge")
    observed = {}
    for k, records in prior["paths"]["g13"].items():
        header = prior["replay"]["metadata"]["columns"]
        totals = dict(zip(header, map(sum, zip(*records, strict=True)), strict=True))
        if len(records) != 31 or any(abs(val - prior["replay"]["g13"][k][col]) > 1e-6 for col, val in totals.items()):
            raise ValueError("archived totals")
        observed[k] = totals
    return {"tokens": cost, "failed": sum(not r["valid"] for r in cases),
            "available": sum(r["valid"] and r["after"]["contains"] for r in cases),
            "pairs": observed}


def generate(panel, cell, flags, i):
    missing, shared, noise = flags
    rows, groups, tape, truth = world(("reopen", panel, cell, i), (0, shared, noise))
    order = list(range(4))
    order.remove(truth)
    order.insert(rng("position", panel, cell, i).randrange(2) + 2 * missing, truth)
    return [tuple(row[k] for k in order) for row in rows], groups, tape, order.index(truth)


def prefix(rows, groups, tape):
    seen = [(groups[j], rows[j][:2], tape[j]) for j in range(4)]
    scores = rank(seen, 2)
    return leader(scores), scores[0][0] > 0


def challenge(rows, groups, tape, incumbent, random_index):
    fits = rank([(groups[j], rows[j], tape[j]) for j in range(4)], 4)
    viable = [h for e, h in fits if e == fits[0][0]]
    if incumbent is not None and incumbent not in viable:
        viable.append(incumbent)
    useful = [j for j in range(4, 8) if len({rows[j][h] for h in viable}) > 1]
    if not useful:
        return incumbent, None
    j = useful[0] if random_index is None else random_index
    if j not in range(4, 8):
        raise ValueError("recycled check")
    frozen = {h: rows[j][h] for h in viable}
    if j not in useful:
        return incumbent, j
    matches = [h for h in viable if frozen[h] == tape[j]]
    return (matches[0] if len(matches) == 1 else incumbent), j


def run(panel):
    cells = {}
    for cell, flags in grid():
        items = [generate(panel, cell, flags, i) for i in range(32)]
        starts = [prefix(*x[:3]) for x in items]
        triggers = [i for i, (_, trig) in enumerate(starts) if trig]
        matched = rng("matched", panel, cell).sample(range(32), len(triggers))
        cell_rows = {}
        for rule, chosen in {"never": [], "always": range(32), "trigger": triggers, "matched": matched}.items():
            for probe in ("split", "random"):
                pairs = []
                for i, (rows, groups, tape, truth) in enumerate(items):
                    h = starts[i][0]
                    check = None
                    if i in chosen:
                        j = None if probe == "split" else rng(panel, cell, i).randrange(4, 8)
                        h, check = challenge(rows, groups, tape, h, j)
                    pairs.append([outcome(h, truth), int(truth < 2 or i in chosen),
                                  4 + int(i in chosen) + int(check is not None), check])
                cell_rows[rule + "-" + probe] = pairs
        cells[cell] = {"start": digest(starts), "triggers": triggers, "matched": matched, "arms": cell_rows}
    return cells


if __name__ == "__main__":
    save("reopen", {"archive": archive(), **{p: run(p) for p in ("test", "transfer")}},
         Path(__file__), G12, G13, G14)
