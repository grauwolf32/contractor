"""One bounded research decision, independent of answers and hidden candidates."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

VERSION = "research-action/1"


@dataclass(frozen=True)
class Fact:
    origin: str
    observed: int
    predictions: tuple[int, ...]
    weight: int = 1


@dataclass(frozen=True)
class Question:
    name: str
    origin: str
    predictions: tuple[int, ...]


@dataclass(frozen=True)
class State:
    candidates: tuple[str, ...]
    facts: tuple[Fact, ...]
    questions: tuple[Question, ...]
    remaining: int
    expandable: bool


@dataclass(frozen=True)
class Decision:
    kind: str
    reason: str
    rank: tuple[tuple[str, int], ...]
    choice: str | None = None

    @property
    def cost(self) -> int:
        return int(self.kind in ("observe", "expand"))


def _identifier(name: str) -> bool:
    return (
        type(name) is str
        and 0 < len(name) <= 48
        and name.isascii()
        and name.isidentifier()
    )


def _integer(value: int) -> bool:
    return type(value) is int and 0 <= value <= 1_000_000


def _valid(state: State) -> None:
    if type(state) is not State:
        raise ValueError("state")
    ids = state.candidates
    if (
        type(ids) is not tuple
        or not 2 <= len(ids) <= 4
        or not all(_identifier(c) for c in ids)
        or len(set(ids)) != len(ids)
        or type(state.expandable) is not bool
        or (state.expandable and len(ids) == 4)
    ):
        raise ValueError("candidates")
    if (
        not _integer(state.remaining)
        or state.remaining > 2
        or type(state.facts) is not tuple
        or len(state.facts) > 10 - state.remaining
        or type(state.questions) is not tuple
        or len(state.questions) > 16
    ):
        raise ValueError("state bounds")
    names = set()
    for item in state.facts + state.questions:
        if (
            type(item) not in (Fact, Question)
            or not _identifier(item.origin)
            or type(item.predictions) is not tuple
            or len(item.predictions) != len(ids)
            or not all(_integer(v) for v in item.predictions)
        ):
            raise ValueError("prediction row")
    for fact in state.facts:
        if (
            type(fact) is not Fact
            or not _integer(fact.weight)
            or not 1 <= fact.weight <= 3
            or not _integer(fact.observed)
        ):
            raise ValueError("fact")
    for query in state.questions:
        if (
            type(query) is not Question
            or not _identifier(query.name)
            or query.name in names
        ):
            raise ValueError("question")
        names.add(query.name)


def decide(
    state: State, *, expansion: str = "fit", selection: str = "separate"
) -> Decision:
    """Rank by weighted contradictions. One origin is one underlying measurement."""
    _valid(state)
    if expansion not in ("fit", "always", "never") or selection not in (
        "separate",
        "first",
    ):
        raise ValueError("policy")
    seen: dict[str, Fact] = {}
    for fact in state.facts:
        old = seen.setdefault(fact.origin, fact)
        if old != fact:
            raise ValueError("inconsistent duplicate origin")

    ids = state.candidates
    scores = {
        name: sum(f.weight for f in seen.values() if f.observed != f.predictions[i])
        for i, name in enumerate(ids)
    }
    rank = tuple(sorted(scores.items(), key=lambda pair: (pair[1], pair[0])))
    (leader, best), (other, second) = rank[:2]
    # An expansion consumes one credit. Never spend the last observation on it.
    if state.remaining >= 2 and state.expandable:
        if expansion == "always":
            return Decision("expand", "fixed", rank)
        if expansion == "fit" and best >= 2:
            return Decision("expand", "poor_fit", rank)

    if state.remaining:
        available = [q for q in state.questions if q.origin not in seen]
        if selection == "first" and available:
            return Decision("observe", "scheduled", rank, available[0].name)
        a, b = ids.index(leader), ids.index(other)

        def score(question: Question) -> tuple[bool, int]:
            values = question.predictions
            pairs = sum(x != y for x, y in combinations(values, 2))
            return values[a] != values[b], pairs

        if available:
            query = max(available, key=score)
            if score(query)[1]:
                return Decision("observe", "separating_predictions", rank, query.name)

    if best == second:
        return Decision("abstain", "tie", rank)
    reason = "budget" if not state.remaining else "no_informative_question"
    return Decision("publish", reason, rank, leader)
