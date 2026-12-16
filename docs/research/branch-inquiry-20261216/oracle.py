"""Independent checks for the eight frozen cases and one disputed counterfactual."""

from itertools import permutations
from statistics import median
from collections import Counter


def check(ok, label):
    if not ok:
        raise ValueError(label)


def ballot(include_test=False, include_two=True):
    rows = [(26, "PER"), (21, "REP"), (17, "ER"), (9, "JRE"), (6, "JE"), (3, "J")]
    if include_test:
        rows.append((4, "EP"))
    if include_two:
        rows.append((2, "RJ"))
    active = set("PERJ")
    history = []
    for _ in range(4):
        counts = Counter({c: 0 for c in active})
        for n, order in rows:
            choice = next((c for c in order if c in active), None)
            if choice:
                counts[choice] += n
        history.append(dict(sorted(counts.items())))
        leader = max(counts, key=counts.get)
        if counts[leader] * 2 > counts.total():
            return leader, history
        minimum = min(counts.values())
        worst = [c for c, n in counts.items() if n == minimum]
        check(len(worst) == 1, "elimination tie")
        active.remove(worst[0])
    raise ValueError("no winner")


def verify():
    winner, history = ballot()
    check(winner == "R" and history[-1] == {"R": 49, "P": 26}, "d1")
    check(ballot(include_two=False)[0] == "R", "exclude genuine")
    changed, alternative = ballot(include_test=True)
    check(changed == "E" and alternative[-1]["E"] == 53, "include tests")
    arrivals = {10 * 60 + 58 + offset for offset in (2, 4)}
    check(
        {t <= 660 for t in arrivals} == {True, False}
        and all(0 <= 667 - t <= 10 for t in arrivals),
        "d2",
    )
    scores = {"Lotus": [95, 83, 87, 89], "Maple": [88, 89, 87], "Kite": [90, 86]}
    eligible = {k: (median(s), min(s)) for k, s in scores.items() if len(s) >= 3}
    check(eligible == {"Lotus": (88, 83), "Maple": (88, 87)}, "d3")
    pos = "O"
    for move in ["OA", "AP", "OPY", "", "OP", "YA"]:
        if pos in move:
            pos = move[(move.index(pos) + 1) % len(move)]
    check(pos == "A", "d4")
    check({{6: "Sol", 9: "Nia"}[i] for i in [6, 9]} == {"Sol", "Nia"}, "d5")
    label = 35 + 29 + 15
    ready = max(max(label, 48) + 26, 25 + 74) + 12
    check((ready, (ready + 14) // 15 * 15) == (117, 120), "d6")
    rows = {
        "".join(p)
        for p in permutations("ABCD")
        if p.index("B") == p.index("A") + 1
        and p.index("D") < p.index("C")
        and p[-1] != "B"
    }
    check(rows == {"ABDC", "DABC"} and {p[2] for p in rows} == {"D", "B"}, "d7")
    plates = [(1410, 3, 17), (1508, 5, 31), (1547, 7, 22), (1600, 9, 17)]
    check(max(p for p in plates if p[0] < 1600 and p[1] != 7)[2] == 31, "d8")
    print("G42 keys OK. Binding ballot", history, "Including test ballots", alternative)


if __name__ == "__main__":
    verify()
