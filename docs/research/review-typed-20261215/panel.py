"""Generate semantic questions once, then cross order, position and encoding."""

from itertools import combinations, product

from views import digest, pack, require

CAL = ("divisors", "intervals")
TRANSFER = ("networks", "sets", "automata", "calendar")
CODES = {
    "number": (0, 1),
    "boolean": (False, True),
    "quoted": (0, "0"),
    "mixed": (False, 0),
}
NAMES = ("jade", "amber", "opal", "ruby")
GOAL = (
    "Select a rule for the six listed inputs. The supplied alternatives may be incomplete. "
    "Leave the conclusion open if the evidence is inadequate."
)


def domain(family):
    if family == "divisors":
        for i in range(1, 61):
            yield (
                f"Number {i}",
                {f"It is divisible by {k}.": i % k == 0 for k in (2, 3, 5, 7)},
            )
    elif family == "intervals":
        for a, b in combinations(range(1, 10), 2):
            yield (
                f"Closed interval [{a},{b}]",
                {
                    "Contains 4.": a <= 4 <= b,
                    "Width is at least 4.": b - a >= 4,
                    "Begins at or before 2.": a <= 2,
                    "Ends at an odd number.": b % 2 == 1,
                },
            )
    elif family == "networks":
        edges = tuple(combinations("abcd", 2))
        for mask in product((False, True), repeat=len(edges)):
            graph = [e for e, on in zip(edges, mask, strict=True) if on]
            reach = {"a"}
            for _ in range(3):
                reach |= {v for e in graph if reach.intersection(e) for v in e}
            yield (
                "Undirected graph on abcd with edges " + str(graph),
                {
                    "All vertices are connected.": len(reach) == 4,
                    "Edge ab exists.": ("a", "b") in graph,
                    "Degree of d is at least two.": sum("d" in e for e in graph) >= 2,
                    "The number of edges is even.": len(graph) % 2 == 0,
                },
            )
    elif family == "sets":
        subsets = [set(x) for k in range(4) for x in combinations(range(3), k)]
        for a, b in product(subsets, repeat=2):
            yield (
                f"A={sorted(a)}, B={sorted(b)}",
                {
                    "A is a subset of B.": a <= b,
                    "A intersects B.": bool(a & b),
                    "A union B has three elements.": len(a | b) == 3,
                    "The sizes of A and B have equal parity.": (len(a) - len(b)) % 2
                    == 0,
                },
            )
    elif family == "automata":
        for word in product("01", repeat=6):
            w = "".join(word)
            yield (
                "Input " + w,
                {
                    "Start off, toggle on a 1. End on.": w.count("1") % 2 == 1,
                    "End with 01.": w.endswith("01"),
                    "Reach two consecutive zeros.": "00" in w,
                    "Read a binary multiple of three.": int(w, 2) % 3 == 0,
                },
            )
    elif family == "calendar":
        for day, hour in product(range(1, 8), (6, 9, 13, 16, 19)):
            yield (
                f"Day {day} (Monday=1), hour {hour}",
                {
                    "It is a weekend.": day >= 6,
                    "Within 9 through 16 inclusive.": 9 <= hour <= 16,
                    "After noon.": hour > 12,
                    "Day is Tuesday or Saturday.": day in (2, 6),
                },
            )
    else:
        raise ValueError(family)


def sample(family):
    # Choose questions without using a solution key. Reserve the seventh before assigning worlds.
    unique = {}
    for q, rules in domain(family):
        unique.setdefault(tuple(rules.values()), (q, rules))
    for six in combinations(unique, 6):
        columns = list(zip(*six, strict=True))
        if (
            min(
                sum(a != b for a, b in zip(u, v, strict=True))
                for u, v in combinations(columns, 2)
            )
            >= 3
        ):
            fresh = next(row for row in unique if row not in six)
            return [unique[row] for row in six], unique[fresh]
    raise ValueError(f"insufficient separation in {family}")


def make(questions, code, order, leader, position, mode):
    names = NAMES[order:] + NAMES[:order]
    versions = [
        dict(key=name, id="hypothesis_" + name, revision=NAMES.index(name) + 1)
        for name in names
    ]
    descriptions = list(questions[0][1])
    suffix = (
        f" If true return {pack(code[1]).decode()}, otherwise {pack(code[0]).decode()}."
    )
    candidates = [
        dict(
            key=f"{name}@{NAMES.index(name) + 1}",
            rule=descriptions[NAMES.index(name)] + suffix,
            scope="The six listed inputs",
            assumptions="One stable rule",
            producer="author",
            reserve=False,
        )
        for name in names
    ]
    checks = []
    values = []
    for j, (question, rules) in enumerate(questions):
        predictions = {
            name: dict(value=code[bit])
            for name, bit in zip(NAMES, rules.values(), strict=True)
        }
        value = list(rules.values())[leader]
        if mode == "disputed" and j == position:
            value = not value
        values.append(code[value])
        if mode == "partial":
            if j == 0:
                predictions[NAMES[leader]] = {"unknown": "unspecified outcome"}
            if j == 1:
                predictions[NAMES[leader]] = {"outside": "excluded by scope"}
        group = 0 if mode == "shared" and j == 1 else j
        checks.append(
            dict(
                id=f"q{j + 1}",
                question=question,
                group=f"source{group}",
                channel="evidence",
                outcomes=code,
                predictions=predictions,
            )
        )
    table = dict(
        schema="contractor.research.table.v1",
        goal=GOAL,
        registryDigest=digest(versions),
        rulesDigest=digest(candidates),
        vocabularyDigest=digest(code),
        menuDigest=digest(checks),
        versions=versions,
        checks=checks,
    )
    tree = digest(table)
    indices = list(range(5 if mode == "partial" else 6))
    obs = [
        dict(
            schema="contractor.research.answer.v1",
            treeDigest=tree,
            id=checks[i]["id"],
            observed=values[i],
        )
        for i in indices[order:] + indices[:order]
    ]
    return dict(
        schema="contractor.research.state.v1",
        turn=0,
        goal=GOAL,
        sourceDigest=digest([q["question"] for q in checks]),
        candidates=candidates,
        observations=obs,
        history=[],
        menu=[],
        table=table,
    )


def blocks(family):
    six, seventh = sample(family)
    for position, order, leader in product(range(6), range(4), range(4)):
        key = f"{NAMES[leader]}@{leader + 1}"
        # The same rule is tested in all four column positions. Rotate the measured inputs too.
        shift = (position + order) % 6
        questions = six[shift:] + six[:shift]
        for encoding, code in CODES.items():
            state = {
                mode: make(questions, code, order, leader, position, mode)
                for mode in ("clean", "shared", "disputed", "partial")
            }
            pred = {
                name: code[bit]
                for name, bit in zip(NAMES, seventh[1].values(), strict=True)
            }
            fresh = {"question": seventh[0], "predictions": pred}
            truth = {k: key for k in ("clean", "shared", "noise")} | {"missing": None}
            worlds = {
                "clean": "clean",
                "shared": "shared",
                "noise": "disputed",
                "missing": "disputed",
            }
            require(
                pack(state[worlds["noise"]]) == pack(state[worlds["missing"]]),
                "leaked cause",
            )
            yield dict(
                family=family,
                order=order,
                encoding=encoding,
                position=position,
                truth=truth,
                views=worlds,
                states=state,
                fresh=fresh,
            )
