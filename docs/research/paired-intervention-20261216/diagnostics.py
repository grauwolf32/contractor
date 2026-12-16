"""Secondary checks. A counterfactual is never a substitute for an observation."""

import re
from collections import Counter

from cases import check
from design import ARMS
from score import answer, hit


def replay(key, *, force_z=0, force_y=0, divisor=None, weighted=False):
    """Apply one specified intervention and propagate its effects to the end."""
    s = key["initial"].copy()
    for i, (x, y, z, t, m) in enumerate(key["ops"], 1):
        if divisor and i == divisor[0]:
            m = divisor[1]
        q = ((3 * s[x] + 2 * s[z] if weighted else s[x] + s[z]) + t) % m
        recipient = (
            z
            if force_z in (-1, i) or (key["family"] == "conditional" and s[z] > s[y])
            else y
        )
        if i == force_y:
            recipient = y
        s[x] -= q
        s[recipient] += q
    return "".join(sorted(s, key=lambda x: (-s[x], x)))


def challenges(keys, runs):
    # Literal model claims annotated after collection, never passed to a Worker.
    cases = {
        "d01": ("FEGHBCAD", {"force_z": -1}),
        "d02": ("BACDHGEF", {"force_z": 3}),
        "d05": ("GCEFHABD", {"divisor": (60, 18)}),
        "d07": ("EFHBGADC", {"divisor": (65, 13)}),
        "d10": ("FAHDEGCB", {"force_z": 19}),
        "d12": ("ECHDFABG", {"force_z": 50}),
        "d16": ("DEABFGCH", {"force_z": 59}),
    }
    for d, (case, change) in cases.items():
        check(case in runs[d + "-X"]["review"], "annotation " + d)
        check(
            replay(keys[d], **change) == case and case != keys[d]["target"],
            d + " alternative",
        )
    print("verified changed outcomes", len(cases))


def weighted_challenges(keys, runs):
    examples = {
        "w02": ("BAGFDHEC", {"force_z": 46}),
        "w04": ("ECGHBDFA", {"force_y": 42}),
        "w06": ("BEHAFGDC", {"force_z": 1}),
        "w07": ("EHCGFBDA", {"divisor": (63, 35)}),
        "w08": ("EHCBDFGA", {"force_y": 38}),
    }
    for d, (code, opts) in examples.items():
        check(
            code in runs[d + "-X"]["review"]
            and replay(keys[d], weighted=True, **opts) == code
            and code != keys[d]["target"],
            d + " alternative",
        )
    print("verified weighted changes", len(examples))


def summarize(keys, runs):
    group = Counter()
    for d, k in keys.items():
        for a in ARMS:
            r = runs.get(d + "-" + a)
            if not r:
                continue
            for stage in r["stages"]:
                writes = [e for e in stage["events"] if "answer" in e]
                text = r["review"] if stage["stage"] == "verify" else r["output"]
                if len(writes) > 1:
                    checkpoints = []
                    total = 0
                    for event in stage["events"]:
                        if event["event"] == "model":
                            total += event["input"] + event["output"]
                        elif "answer" in event:
                            checkpoints.append(total)
                    extra = checkpoints[-1] - checkpoints[0]
                    group[a + "RewriteTokens"] += extra
                    group[a + "Multiple"] += 1
                    print(
                        d,
                        a,
                        stage["stage"],
                        "between first and last write",
                        extra,
                        "of",
                        total,
                        len(writes),
                        "writes",
                    )
                    first = writes[0]["text"]
                    group["multiple"] += 1
                    group["changed"] += int(answer(first) != answer(text))
                    group["fixed"] += int(hit(text, k) and not hit(first, k))
                    group["harmed"] += int(not hit(text, k) and hit(first, k))
                group["stages"] += 1
                group["writes"] += len(writes)
                group["overWords"] += int(len((text or "").split()) >= 350)
                group["rejectedTools"] += len(stage["rejected"])
                group["length"] += sum(
                    "length" in e.get("finish", []) for e in stage["events"]
                )
                if k["alternative"] and answer(text) == "OPEN":
                    # Corroboration by explicit witnesses is stricter than the task.
                    reported = re.findall(
                        r"(?<![A-Z])(?:[A-H][ ,→>\-]*){7}[A-H](?![A-Z])", text
                    )
                    codes = {re.sub(r"[^A-H]", "", p) for p in reported}
                    name = a + ("v" if stage["stage"] == "verify" else "")
                    group[name + "Open"] += 1
                    group[name + "Both"] += int(set(k["outcomes"]) <= codes)
    print("diagnostics", dict(group))


if __name__ == "__main__":
    from check import load

    data = load("results")["runs"]
    keys = load("materials-keys")
    challenges(keys, data)
    summarize(keys, data)
    extra = load("weighted-results")["runs"]
    weighted_challenges(load("weighted-keys"), extra)
    summarize(load("weighted-keys"), extra)
