"""Recheck immutable local evidence without calling a model or loading agent code."""

from pathlib import Path

from kit.contract import require

from .cycle import HERE, check_actions, check_review, compact
from .runner import accept, decode, encode, sha
from .score import compare, select, validate_probabilities


def recount(root: Path):
    def read(key, suffix=".json"):
        with (root / (key + suffix)).open("rb") as f:
            raw = f.read((4 << 20) + 1)
        require(len(raw) <= 4 << 20, "entry too large")
        return raw if suffix == ".bin" else decode(raw)

    require(not (root / "failed.json").exists(), "interrupted study")
    result = read("result")
    require(
        2 <= result["versions"] <= 6 and result["runs"] == result["versions"] + 3,
        "attempt count",
    )
    ids = set()
    pool = {}
    rows = {}

    def receipt(key):
        value = read(key + "-receipt")
        data = read(key, ".bin")
        require(
            value["state"] == "succeeded"
            and value["output"]["revision"]
            and value["runId"] not in ids
            and value["outputDigest"] == sha(data)
            and value["inputDigest"] == read(key + "-request")["sha256"],
            "invalid receipt",
        )
        ids.add(value["runId"])
        return data

    expected = [(1, None), (1, None)]
    final = {"chosen": None, "status": "abstained", "holdoutOpened": False}
    for b in range(1, 5):
        while b < 4 and len(pool) < len(expected):
            i = len(pool)
            k = "V" + str(i + 1)
            v = accept(receipt(k))
            record = read(k + "-registered")
            require(
                (record["registeredBefore"], record["parent"]) == expected[i]
                and expected[i][0] == b
                and record["author"] == read(k + "-receipt")["runId"]
                and all(record[f] == v[f] for f in ("digest", "files", "proposal")),
                "registration mismatch",
            )
            pool[k] = v
        before = read(f"pool-{b}")
        require(before == {k: v["digest"] for k, v in pool.items()}, "pool changed")
        forecast = read(f"forecast-{b}")
        obs = read(f"observed-{b}")
        require(
            sha(encode(forecast)) == obs["forecastDigest"]
            and set(forecast) == set(obs["rows"]) == set(obs["scores"]) == set(pool),
            "forecast identity",
        )
        scores = {}
        matrix = {}
        shared = None
        for k in pool:
            f = forecast[k]
            data = obs["rows"][k]
            require(
                f["source"] == pool[k]["digest"]
                and f["rows"]
                == [
                    {field: r[field] for field in ("day", "symbol", "p")} for r in data
                ],
                "changed prediction",
            )
            count = len(pool[k]["proposal"]["components"])
            for r in data:
                require(
                    r["y"] is None or (type(r["y"]) is int and r["y"] in (0, 1)),
                    "changed label",
                )
                validate_probabilities(
                    {name: [p] for name, p in r["p"].items()}, count, 1
                )
            cells = [(r["day"], r["symbol"], r["y"]) for r in data]
            require(
                len({c[:2] for c in cells}) == len(cells)
                and (shared is None or shared == cells),
                "changed coverage",
            )
            shared = cells
            for i, r in enumerate(data):
                rows[f"B{b}-{k}-{i + 1}"] = {"candidate": k, "block": b, **r}
            score = compare(data)
            if f["matrix"] in matrix:
                score["duplicateOf"] = matrix[f["matrix"]]
            else:
                matrix[f["matrix"]] = k
            if b == 4:
                halves = [
                    compare([r for r in data if (r["day"] < "2026-07-01") == early])
                    for early in (True, False)
                ]
                score.update(
                    halves=halves,
                    stable=score["passes"] and all(h["passes"] for h in halves),
                )
                final.update(
                    chosen=k,
                    status="stable" if score["stable"] else "not_supported",
                    holdoutOpened=True,
                    halves=[compact({k: h})[k] for h in halves],
                )
            require(score == obs["scores"][k], "loss drift")
            scores[k] = score
        if b < 3:
            d = f"decision-{b}"
            actions = check_actions(
                decode(receipt(d)),
                {k: v for k, v in rows.items() if v["block"] == b},
                6 - len(pool),
            )
            require(actions == read(d + "-accepted")["actions"], "changed choice")
            expected.extend(
                (b + 1, a["candidate"] if a["kind"] == "refine" else None)
                for a in actions
                if a["kind"] in ("explore", "refine")
            )
        elif b == 3:
            chosen = select(scores, pool)
            require(
                read("selected") == {"chosen": chosen, "pool": list(pool)}
                and chosen == result["chosen"]
                and len(pool) == result["versions"]
                and result["holdoutOpened"] == bool(chosen),
                "selection drift",
            )
            if chosen is None:
                require(
                    result["status"] == "abstained"
                    and not any(
                        (root / f).exists()
                        for f in (
                            "pool-4.json",
                            "forecast-4.json",
                            "observed-4.json",
                            "locked.json",
                            "replay.json",
                        )
                    ),
                    "invalid abstention",
                )
                break
            require(
                read("replay") == forecast[chosen]
                and read("locked")
                == {
                    "source": pool[chosen]["digest"],
                    "candidate": chosen,
                    "receipt": read(chosen + "-receipt"),
                    "model": sha((HERE / "model.py").read_bytes()),
                    "rules": sha((HERE / "score.py").read_bytes()),
                },
                "replay drift",
            )
            pool = {chosen: pool[chosen]}
    review = decode(receipt("review"))
    check_review(review, rows)
    require(
        encode(read("observation")) == encode(final)
        and encode({k: result[k] for k in final}) == encode(final)
        and ("halves" in result) == result["holdoutOpened"]
        and len(ids) == result["runs"]
        and review == result["review"]
        and result["claim"] == (result["status"] == "stable" and review["support"]),
        "invalid review",
    )
    return result
