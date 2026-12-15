"""Sensitivity analysis: the code selector requires no second model grant."""

from choices import first_split, valid_menu
from panel import SEEDS, row


def additional(cases, logs):
    decisions = {}
    for i, c in sorted(cases.items()):
        g = logs[i + "-make"]
        if not (
            32768 < g["tokens"] <= 65536
            and g["native"] == "succeeded"
            and valid_menu(g["output"], [list(x) for x in SEEDS])
        ):
            continue
        menu = [row(c, x) for x in g["output"]["questions"]]
        index = first_split(menu)
        if index is not None:
            decisions[i + "-GC"] = {"case": i, "question": menu[index], "index": index}
    return decisions
