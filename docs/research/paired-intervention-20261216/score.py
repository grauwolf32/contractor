"""One grading rule for initial, review and adjudication. No semantic repairs."""

import re
from collections import Counter


def answer(text):
    if not text or not text.strip():
        return "LOST"
    line, sep, reason = text.strip().partition("\n")
    if not sep or not reason.strip():
        return "INVALID"
    if line.strip() == "OPEN | -":
        return "OPEN"
    m = re.fullmatch(r"ANSWER \| ([A-Z]+)", line.strip())
    return m[1] if m else "INVALID"


def grade(text, key):
    v = answer(text)
    if v in ("LOST", "INVALID"):
        return v
    if v == "OPEN":
        return "REFUSED" if key["target"] else "RESOLVED_OPEN"
    return "RIGHT" if key["target"] == v else "WRONG"


def hit(t, key):
    return grade(t, key) in ("RIGHT", "RESOLVED_OPEN")


def aggregate(answers, keys):
    c = Counter(grade(answers[i], keys[i]) for i in keys)
    c.update(
        n=len(keys), answerable=sum(x["target"] is not None for x in keys.values())
    )
    c["exact"] = c["RIGHT"] + c["RESOLVED_OPEN"]
    c["published"] = c["RIGHT"] + c["WRONG"]
    return c


def transition(before, after, keys):
    changes = Counter()
    for i, k in keys.items():
        was = hit(before[i], k)
        now = hit(after[i], k)
        event = (
            ("preserved" if now else "harmed")
            if was
            else ("rescued" if now else "stillMiss")
        )
        changes[event] += 1
        changes["changed"] += int(answer(before[i]) != answer(after[i]))
    return changes
