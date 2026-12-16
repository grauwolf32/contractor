"""Outside the Worker. Exhaust one complete period, then all surviving lifts."""

import json
from pathlib import Path


def require(cond, message):
    if not cond:
        raise ValueError(message)


def verify(row):
    x = row["case"]
    a, b, c, d, k = (x[i] for i in ("a", "b", "c", "d", "k"))
    left = b
    starts = []
    for z in range(1_000_003):
        if left < 9:
            starts.append(z)
        left += a
        if left >= 1_000_003:
            left -= 1_000_003
    require(len(starts) == 9, "period")
    hits = []
    for y in starts:
        while y < 9_700_000_000:
            transform = {
                "linear": lambda n: n,
                "square": lambda n: n**2,
                "quotient": lambda n: divmod(n, k)[0],
                "rotation": lambda n: int(f"{n:010d}"[5:] + f"{n:010d}"[:5]),
            }[x["family"]]
            if divmod(c * transform(y) + d, 1_000_033)[1] <= 10:
                hits.append(y)
            y += 1_000_003
    require(sorted(hits) == row["hits"], row["id"])
    mode = (
        "true"
        if not hits
        else "alert"
        if set(hits).intersection(x["alarms"])
        else "hidden"
    )
    require(mode == row["mode"] and len(hits) <= 1, "rare")
    return hits


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("cases.json").read_text())
    for item in data:
        verify(item)
    print("Independently checked", len(data), "claims")
