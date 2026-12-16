"""Independently read only visible English clauses and assign performers by slot."""

import re
from collections import Counter
from itertools import permutations

from cases import HERE, LEVELS, dump, generate, require


def pred(sentence):
    if sentence == "One line is illegible. It imposes no condition.":
        return lambda order: True
    s = sentence.split("For this performance it is ")[1]
    polarity, clause = s[:-1].split(" that ")
    require(polarity in ("true", "false"), sentence)
    words = clause.split()
    if clause.startswith("exactly one"):
        names = re.findall(r"[A-Z][a-z]+", clause)
        a, b, c, d = names

        def match(x):
            return sum([x.index(a) < x.index(b), x.index(c) < x.index(d)]) == 1
    elif clause.startswith("the distance"):
        a, b = words[6], words[8]

        def match(x):
            return max(x.index(a), x.index(b)) - min(x.index(a), x.index(b)) <= int(
                words[-1]
            )
    elif "lies strictly" in clause:
        a, b, c = words[0], words[4], words[6]

        def match(x):
            return [v for v in x if v in {a, b, c}][1] == a
    elif "same parity" in clause:
        a, b = words[0], words[2]

        def match(x):
            return (a in x[::2]) == (b in x[::2])
    else:
        a, verb, b = words
        require(verb == "precedes", clause)

        def match(x):
            return b in x[x.index(a) + 1 :]

    return lambda x: match(x) == (polarity == "true")


def parse(row):
    head, *facts = row["material"].splitlines()
    names = head.split(": ")[1].split(".")[0].split(", ")
    require(
        len(names) == len(set(names)) and f"1 to {len(names)} in chronological" in head,
        "roster",
    )
    slot = int(row["goal"].split("slot ")[1].split("?")[0]) - 1
    rules = {line[1:5]: line[7:] for line in facts}
    require(len(facts) == len(rules) and 0 <= slot < len(names), "input")
    return names, slot, rules


def solve(row, replace=None, drop=None, only=None):
    names, _slot, lines = parse(row)
    checks = [
        pred(text)
        for code, text in (lines | (replace or {})).items()
        if code != drop and (only is None or code in only)
    ]
    return sorted(
        " ".join(x) for x in permutations(names) if all(test(x) for test in checks)
    )


def answer(row, solutions):
    require(solutions, "inconsistent")
    slot = parse(row)[1]
    labels = {x.split()[slot] for x in solutions}
    return next(iter(labels)) if len(labels) == 1 else None


def gate(errors, correct):
    if errors >= 4 and correct >= 4:
        return "test"
    if correct >= 9:
        return "harder"
    if errors >= 9:
        return "simpler"
    return "stop"


def main():
    seen = set()
    for level in LEVELS:
        docs, keys = generate(level)
        for name, obj in [("docs", docs), ("keys", keys)]:
            require(
                (HERE / f"{level}-{name}.json").read_text() == dump(obj), "regenerate"
            )
        for prefix in "ch":
            subset = {i: r for i, r in docs.items() if i.startswith(prefix)}
            require(
                Counter(keys[i]["kind"] for i in subset)
                == {"unique": 6, "same": 3, "open": 3},
                "balance",
            )
            for i, row in subset.items():
                tag = level + i
                require(
                    set(row) == {"goal", "material"} and row["material"] not in seen,
                    tag,
                )
                seen.add(row["material"])
                require(("lies strictly" in row["material"]) == (prefix == "h"), tag)
                k = keys[i]
                current = solve(row)
                require(
                    current == k["solutions"] and answer(row, current) == k["answer"],
                    tag,
                )
                revised = solve(row, replace=k["replace"])
                require(
                    revised == k["alternative"] and answer(row, revised) != k["answer"],
                    tag,
                )
                require(solve(row, drop=k["drop"]) == current, tag)
                pivot = next(iter(k["replace"]))
                both = solve(row, drop=pivot)
                require(both == k["withoutPivot"] and answer(row, both) is None, tag)
                if k["kind"] == "same":
                    require(len(current) > 1, tag)
                if k["kind"] == "unique":
                    require(len(current) == 1, tag)
                if k["kind"] == "open":
                    require(len(current) > 1, tag)
        print(
            level, "24 dossiers, replacement, omission and redundant control verified"
        )
    require(
        [gate(*pair) for pair in [(3, 9), (9, 3), (4, 4), (4, 3)]]
        == ["harder", "simpler", "test", "stop"],
        "gate",
    )


if __name__ == "__main__":
    main()
