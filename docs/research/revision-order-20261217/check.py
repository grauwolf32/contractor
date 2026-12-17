"""Public format checker. The prediction program runs only in the Worker sandbox."""

import json
from pathlib import Path

SIDE = 16
CELLS = SIDE * SIDE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(case, submission):
    require(
        type(submission) is dict and set(submission) == {"rules", "questions"},
        "rules and questions",
    )
    rules = submission["rules"]
    old = case.get("pool", [])
    lo, hi = (0, 2) if old else (1, 3)
    require(type(rules) is list and lo <= len(rules) <= hi, "number of new rules")
    fingerprints = {r["bits"] for r in old}
    for r in rules:
        require(type(r) is dict and set(r) == {"description", "bits"}, "rule shape")
        d, b = r["description"], r["bits"]
        require(
            type(d) is str
            and d.isprintable()
            and 3 <= len(d.strip())
            and len(d) <= 360,
            "short description",
        )
        require(
            type(b) is str and len(b) == CELLS and set(b) <= {"0", "1"}, "bit string"
        )
        require(b not in fingerprints, "duplicate predictions, drop the duplicate")
        fingerprints.add(b)
    questions = submission["questions"]
    count = 2 if old else 4
    require(
        type(questions) is list and len(questions) == count, f"choose {count} questions"
    )
    known = {(x, y) for x, y, _ in case["observations"]}
    for p in questions:
        require(
            type(p) is list
            and len(p) == 2
            and all(type(i) is int and 0 <= i < SIDE for i in p),
            "integer pairs 0..15",
        )
        require(tuple(p) not in known, "choose distinct fresh inputs")
        known.add(tuple(p))


def read_answer(case, text):
    require(len(text.encode()) <= 8192 and len(text.strip()) >= 16, "short rationale")
    if case["turn"] == "final":
        value = text.splitlines()[0]
        require(
            value in {"OPEN", *(r["id"] for r in case["pool"])},
            "first line must be the ID or OPEN",
        )
        return value
    return None


def main():
    # Only invoked explicitly inside the agent's isolated directory.
    import runpy

    c = json.loads(Path("case.json").read_bytes())
    proof = Path("proof")
    read_answer(c, (proof / "README.md").read_text())
    if c["turn"] != "final":
        solution = runpy.run_path(str(proof / "solution.py"))
        out = []
        for description, fn in solution["rules"]:
            vals = [fn(x, y) for x in range(SIDE) for y in range(SIDE)]
            require(all(v in (0, 1) for v in vals), "binary output")
            out.append(
                {"description": description, "bits": "".join(str(int(v)) for v in vals)}
            )
        proposal = {"rules": out, "questions": [list(q) for q in solution["questions"]]}
        validate(c, proposal)
        (proof / "forecasts.json").write_text(json.dumps(proposal) + "\n")
        for x, y in proposal["questions"]:
            print(x, y, [r["bits"][x * SIDE + y] for r in c.get("pool", []) + out])
    print("Format accepted.")


if __name__ == "__main__":
    main()
