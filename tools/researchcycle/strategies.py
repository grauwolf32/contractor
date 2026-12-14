"""Five action selectors over one bounded, finite research experiment."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

from experiment import bounded, canonical
from policy import Fact, Question, State, _identifier, _integer, decide

VERSION = "research-strategies/1"
STRATEGIES = ("naive", "explore_verify", "discrimination", "falsification", "adaptive")
RULES = ("A", "B", "C", "D")
MAX_BUDGET = 6


@dataclass(frozen=True)
class Turn:
    """The selector sees only active columns and observations already acquired."""

    candidates: tuple[str, ...]
    facts: tuple[Fact, ...]
    questions: tuple[Question, ...]
    rank: tuple[tuple[str, int], ...]
    memory: tuple[str, ...]
    remaining: int

    def actions(self) -> tuple[str, ...]:
        choices = ["stop"]
        if self.remaining:
            if len(self.candidates) == 2 and self.remaining >= 2 and self.questions:
                choices.append("expand")
            choices.extend("observe " + q.name for q in self.questions)
            choices.extend("reread " + origin for origin in self.memory)
        return tuple(choices)


def select_action(
    name: str, turn: Turn, model: Callable[[str], str] | None
) -> tuple[str, str]:
    """Select from visible evidence for a simulated or executable turn."""
    if name not in STRATEGIES:
        raise ValueError("unknown strategy")
    actions = turn.actions()
    if len(actions) == 1:
        return "stop", "budget" if not turn.remaining else "exhausted"
    if name == "naive":
        if model is None:
            raise ValueError("naive requires a model or replayed choices")
        prompt = {
            "task": (
                "Identify the rule. Reply with exactly one listed action. "
                "Each action costs one except stop. Expand adds two rules. "
                "Observe buys a new source. Reread replaces a memory with its original. "
                "Stop selects the fewest disagreements or abstains on a tie."
            ),
            "turn": asdict(turn),
            "actions": actions,
        }
        reply = model(canonical(prompt).decode("ascii"))
        if type(reply) is not str or len(reply) > 96 or reply not in actions:
            raise ValueError("illegal model action")
        return reply, "model"

    if name != "adaptive" and "expand" in actions:
        return "expand", "explore"

    indices = [turn.candidates.index(rule) for rule, _ in turn.rank]
    best = turn.rank[0][1]
    near = [
        i
        for i, (_, score) in zip(indices, turn.rank, strict=True)
        if score <= turn.rank[1][1]
    ]
    useful = [q for q in turn.questions if len(set(q.predictions)) > 1]

    if name == "adaptive":
        # A summary at odds with a top candidate can be checked at its source.
        if best:
            for fact in turn.facts:
                if fact.origin in turn.memory and any(
                    fact.predictions[i] != fact.observed
                    for i, (_, score) in zip(indices, turn.rank, strict=True)
                    if score == best
                ):
                    return "reread " + fact.origin, "contested_memory"
        checked = any(f.origin not in turn.memory for f in turn.facts)
        if "expand" in actions and (
            not useful or (checked and (best > 0 or best == turn.rank[1][1]))
        ):
            return "expand", "unresolved_pool"

    if not useful:
        return "stop", "no_discriminator"

    def split(q: Question) -> tuple[int, int]:
        def separated(pool):
            return sum(
                q.predictions[i] != q.predictions[j] for i, j in combinations(pool, 2)
            )

        return separated(near), separated(indices)

    def oppose(q: Question) -> tuple[int, int]:
        # A single contrary outcome should support as many rivals as possible.
        leader = q.predictions[indices[0]]
        alternatives = Counter(x for x in q.predictions if x != leader)
        return max(alternatives.values()), sum(alternatives.values())

    if name == "explore_verify":
        # Keep verification deliberately simple. Test the closest rival first.
        question = max(
            useful, key=lambda q: q.predictions[indices[0]] != q.predictions[indices[1]]
        )
        reason = "verify_top_two"
    elif name == "falsification" or (name == "adaptive" and best < turn.rank[1][1]):
        question, reason = max(useful, key=oppose), "challenge_leader"
    else:
        question, reason = max(useful, key=split), "separate_contenders"
    return "observe " + question.name, reason


def _validate(world: dict) -> dict[str, int]:
    if type(world) is not dict or set(world) != {"memory", "predictions", "answers"}:
        raise ValueError("world fields")
    rows, table, answers = world["memory"], world["predictions"], world["answers"]
    if type(rows) is not list or len(rows) > 4:
        raise ValueError("memory rows")
    if (
        type(table) is not dict
        or type(answers) is not dict
        or len(table) > 20
        or table.keys() != answers.keys()
    ):
        raise ValueError("source table")

    for key, values in table.items():
        if not _identifier(key):
            raise ValueError("source name")
        if (
            type(values) is not list
            or len(values) != len(RULES)
            or not all(map(_integer, values))
            or not _integer(answers[key])
        ):
            raise ValueError("measurement")
    known = {}
    for row in rows:
        if type(row) is not dict or set(row) != {"origin", "value"}:
            raise ValueError("memory fields")
        key, value = row["origin"], row["value"]
        if type(key) is not str or key not in table or not _integer(value):
            raise ValueError("memory")
        if known.setdefault(key, value) != value:
            raise ValueError("conflicting memory copies")
    if len(table) - len(known) > 16:
        raise ValueError("too many questions")
    return known


def simulate(
    world: dict,
    strategy: str,
    *,
    budget: int = 3,
    model: Callable[[str], str] | None = None,
) -> dict:
    if (
        strategy not in STRATEGIES
        or type(budget) is not int
        or not 0 <= budget <= MAX_BUDGET
    ):
        raise ValueError("strategy or budget")
    known = _validate(world)
    memory = set(known)
    table = world["predictions"]
    ids = RULES[:2]
    events = []
    for remaining in range(budget, -1, -1):
        facts = tuple(
            Fact(k, known[k], tuple(table[k][: len(ids)])) for k in sorted(known)
        )
        questions = tuple(
            Question(k, k, tuple(table[k][: len(ids)]))
            for k in sorted(table.keys() - known.keys())
        )
        # Ask the pinned two-credit policy only for its terminal ranking.
        # The outer loop owns scheduling and the actual remaining budget.
        final = decide(State(ids, facts, questions, 0, False))
        turn = Turn(ids, facts, questions, final.rank, tuple(sorted(memory)), remaining)
        action, reason = select_action(strategy, turn, model)
        if action not in turn.actions():
            raise RuntimeError("unavailable action")
        event = {
            "turn": asdict(turn),
            "action": action,
            "reason": reason,
            "cost": int(action != "stop"),
        }
        events.append(event)
        if action == "stop":
            return {
                "version": VERSION,
                "strategy": strategy,
                "events": events,
                "budget": budget,
                "spent": budget - remaining,
                "remaining": remaining,
                "winner": final.choice,
                "outcome": final.kind,
            }
        if action == "expand":
            ids = RULES
        else:
            _, origin = action.split()
            known[origin] = world["answers"][origin]
            memory.discard(origin)
            event["received"] = {"origin": origin, "value": known[origin]}
    raise RuntimeError("expected a terminal turn")


def _stdin(prompt: str) -> str:
    print(prompt, flush=True)
    raw = sys.stdin.buffer.readline(97)
    if not raw or len(raw) > 96:
        raise ValueError("missing or oversized command")
    return raw.decode("ascii").rstrip("\r\n")


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy", choices=STRATEGIES)
    parser.add_argument("world", type=Path)
    parser.add_argument("--budget", type=int, default=3)
    args = parser.parse_args()
    try:
        world = json.loads(bounded(args.world, 65536), object_pairs_hook=_unique)
        report = simulate(world, args.strategy, budget=args.budget, model=_stdin)
    except (ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))
    print(canonical(report).decode("ascii"))


if __name__ == "__main__":
    main()
