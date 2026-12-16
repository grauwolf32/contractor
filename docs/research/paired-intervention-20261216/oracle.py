"""Independent checks for the full-code keys. No live model or stand imports."""

from itertools import permutations

from cases import check


def routes(data):
    a, b, c, d, e, f = data["rule"]
    best = 10**9
    choices = {}

    def walk(path, missing, cost):
        nonlocal best
        if not missing:
            total = cost + data["dist"][path[-1]]["Z"]
            if total < best:
                best = total
                choices.clear()
            if total == best:
                choices[path[1:]] = total
            return
        for v in missing:
            if v == b and a in missing:
                continue
            add = data["dist"][path[-1]][v]
            if path[-1] == c and v == d:
                add -= 14
            if v == e and f in missing:
                add += 11
            walk(path + v, missing.replace(v, ""), cost + add)

    walk("Z", data["names"][1:], 0)
    return choices


def funding(data):
    best = -100000
    chosen = {}
    for mask in range(1 << len(data["names"])):
        if mask.bit_count() != 6:
            continue
        code = ""
        cash = days = value = 0
        for i, k in enumerate(data["names"]):
            if mask & (1 << i):
                a, b, m = data["projects"][k]
                cash += a
                days += b
                value += m
                value += sum(data["adj"].get(x + k, 0) for x in code)
                code += k
        if cash > data["price"] or days > data["days"]:
            continue
        if value > best:
            best = value
            chosen.clear()
        if value == best:
            chosen[code] = -value
    return chosen


def orders(data):
    def has_count(p, chars, diff, required):
        a, b, c, d, e, f = map(p.index, chars)
        return sum([a < b, c == d + diff or d == c + diff, e < f]) == required

    return {
        "".join(p): 0
        for p in permutations(data["names"])
        if all(has_count(p, *card) for card in data["cards"])
    }


def election(data):
    pending = [("", data["rows"])]
    result = {}
    while pending:
        gone, rows = pending.pop()
        counts = {
            k: sum(n for votes, n in rows if votes.startswith(k))
            for k in data["names"]
            if k not in gone
        }
        needed = sum(n for votes, n in rows if votes) // 2 + 1
        check(needed > 1, "all exhausted")
        h = max(counts, key=counts.get)
        if counts[h] >= needed:
            result[gone + h] = counts[h]
            continue
        for x, val in counts.items():
            if val == min(counts.values()):
                pending.append((gone + x, [(s.replace(x, ""), n) for s, n in rows]))
    return result


def verify(key):
    calc = {"route": routes, "grants": funding, "order": orders, "ballot": election}
    answers = calc[key["family"]](key["data"])
    check(answers == key["witness"], "independent witness " + str(key["seedIndex"]))
    check(
        (next(iter(answers)) if len(answers) == 1 else None) == key["target"],
        "independent target",
    )
