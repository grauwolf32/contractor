"""Third calculation of the complete solution sets with SageMath."""

import json

from sage.all import Zmod

mod = Zmod(1000003)
with open("cases.json", encoding="utf-8") as f:
    data = json.load(f)
for rec in data:
    c = rec["case"]
    answers = []
    for i in range(9):
        n0 = int(mod(i - c["b"]) / mod(c["a"]))
        for n in range(n0, 9700000000, 1000003):
            y = n
            if c["family"] == "square":
                y = n * n
            if c["family"] == "rotation":
                hi, lo = divmod(n, 100000)
                y = 100000 * lo + hi
            if c["family"] == "quotient":
                y = (n - n % c["k"]) // c["k"]
            if (c["c"] * y + c["d"]) % 1000033 < 11:
                answers.append(n)
    if sorted(answers) != rec["hits"]:
        raise ValueError(rec["id"])
print("Sage confirmed all", len(data), "solution sets")
