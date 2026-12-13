"""Check frozen research inputs offline without loading them as current catalogs."""

from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOTS = (
    "tests/eval/context_compaction/validation_pilot/catalog",
    "tests/eval/workflow_improvements/testdata/catalog",
    "configs/evals/long-source-cycle",
    "configs/evals/long-source-cycle-budget32k",
    "configs/evals/long-source-summary24-repair",
)


def main() -> None:
    expected = {}
    for line in (HERE / "history.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name in expected:
            raise SystemExit(f"Duplicate archived path {name}")
        expected[name] = digest

    actual = {}
    for root in ROOTS:
        files = [p for p in (REPO / root).rglob("*") if p.is_file()]
        if not files:
            raise SystemExit(f"Empty or missing archived catalog {root}")
        for path in files:
            actual[path.relative_to(REPO).as_posix()] = sha256(
                path.read_bytes()
            ).hexdigest()

    changed = sorted(
        name
        for name in actual.keys() | expected.keys()
        if actual.get(name) != expected.get(name)
    )
    if changed:
        raise SystemExit(
            "Missing, extra or changed research inputs\n" + "\n".join(changed)
        )
    print(
        f"Verified {len(expected)} frozen files across {len(ROOTS)} research catalogs"
    )


if __name__ == "__main__":
    main()
