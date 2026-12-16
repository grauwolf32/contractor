"""Reproduce the G41F Project inputs. Only the two text files enter each Project."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
CELLS = {"v1": "15:11", "v2": "-----", "v3": "15:10"}
ORDER = ["v1-H", "v2-L", "v3-H", "v3-L", "v2-H", "v1-L"]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def cases():
    template = (HERE / "material.txt").read_text().strip()
    goal = (HERE / "goal.txt").read_text().strip()
    check(template.count("{{ENTRY}}") == 1, "entry count")
    result = {}
    for key, entry in CELLS.items():
        text = template.replace("{{ENTRY}}", entry)
        rule = text.index("15:10 inclusive")
        register = text.index("seal S-92")
        value = text.index("15:03   ") + len("15:03   ")
        mapping = text.index("bay K serves the Fern Room")
        check(text[value : value + 5] == entry, "cell")
        check(register - rule > 1024 and mapping - value > 1024, "separated links")
        check(len(text.encode()) <= 32768, "material size")
        parts = [
            text[text.index("09:00") : text.index("09:25")],
            text[text.index("14:30") : text.index("15:32")],
            text[text.index("16:20") :],
        ]
        check(all(len(x) <= 1024 for x in parts), "three quotes suffice")
        possible = ["15:10", "15:11"] if entry == "-----" else [entry]
        outcomes = {"Fern" if t <= "15:10" else "Copper" for t in possible}
        check(
            outcomes
            == {"v1": {"Copper"}, "v2": {"Fern", "Copper"}, "v3": {"Fern"}}[key],
            "oracle",
        )
        result[key] = {"goal": goal, "material": text}
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            {i: {k: digest(x) for k, x in d.items()} for i, d in cases().items()},
            indent=2,
        )
    )
