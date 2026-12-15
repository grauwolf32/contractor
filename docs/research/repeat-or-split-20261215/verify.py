"""Scalar likelihood audit, controls and independent accounting from paired decisions."""

import argparse
from math import isclose, prod

import numpy as np
from choice import STOP, choose, evaluate
from experiment import ROOT, decisions, observe
from panel import CAL, TEST, check, draw, stream


def scalar(x, y, k, q, answer):
    # Rebuild a list of independent readings at each input. For unknown predictions
    # enumerate latent outcomes. Under omission enumerate each exception location.
    data = [[v] for v in y]
    if q >= len(y):
        data.append([answer])
        x = x[: len(y)] + [x[q]]
    elif q >= 0:
        data[q].append(answer)
    hypotheses = list(zip(*x[: len(data)], strict=True))
    probs = []
    stubs = []
    scores = []
    mistakes = []
    for rule in hypotheses:
        regular = []
        exception = []
        hits = 0
        errors = 0
        for forecast, observations in zip(rule, data, strict=True):
            terms = [
                prod(0.9 if val == reading else 0.1 / (k - 1) for reading in observations)
                for val in range(k)
            ]
            if forecast < 0:
                regular.append(sum(terms) / k)
                exception.append(sum(terms) / k)
            else:
                regular.append(terms[forecast])
                exception.append(sum(p for i, p in enumerate(terms) if i != forecast) / (k - 1))
                hits += observations.count(forecast)
                errors += len(observations) - observations.count(forecast)
        probs.append(prod(regular))
        alt = 0
        for location in range(len(y)):
            factors = regular[: len(y)]
            factors[location] = exception[location]
            alt += prod(factors)
        stubs.append(alt / len(y) / (k if q >= len(y) else 1))
        scores.append(hits - errors)
        mistakes.append(errors)
    best = max(probs)
    key = probs.index(best) if sum(isclose(t, best, rel_tol=1e-12) for t in probs) == 1 else -1
    winner = scores.index(max(scores))
    accept = (
        scores.count(max(scores)) == 1
        and mistakes[winner] <= 1
        and scores[winner] + mistakes[winner] > 0
    )
    return key, best / (sum(probs) + sum(stubs) / 3), winner if accept else -1


def counterexample():
    # A and B make exactly the same prediction at the first two inputs. The
    # third is a separating question, and observing it resolves the tie.
    x = np.array([[[0, 0, 1], [1, 1, 0], [0, 1, 0], [1, 1, 1]]])
    y = np.array([[0, 1]])
    actions, signals = choose(x, y, np.array([0]), np.random.default_rng(42))
    check(signals["tie"][0] and actions["new"][0] == 2, "tied selective example")
    for action, answer, expected in [(STOP, -1, -1), (0, 0, -1), (1, 1, -1), (2, 0, 0), (2, 1, 1)]:
        key, prob, simple = evaluate(x, y, 2, np.array([action]), np.array([answer]))
        check(int(key[0]) == int(simple[0]) == expected, "counterexample")
        if expected >= 0:
            # Separating versions does not guarantee sufficient evidence.
            check(isclose(prob[0], (0.84375, 0.8516355140186916)[answer]), "post-check mass")
            check(bool(prob[0] >= 0.85) == (answer == 1), "admission after a split")
    # No support can be acquired by an unknown or out-of-scope answer.
    for missing in (-1, -2):
        z = x.copy()
        z[0, 2, :] = missing
        key, _, simple = evaluate(z, y, 2, np.array([2]), np.array([0]))
        check(key[0] == simple[0] == -1, "unavailable forecast")


def validate(names):
    checked = 0
    for name in names:
        w = draw(name)
        actions, _ = choose(w.forecasts, w.observed, w.lineage, stream(name, 2))
        for arm in ("stop", "new", "random", "repeat"):
            selected = actions[arm]
            q, answer = observe(w, selected)
            keys, probs, simple = decisions(w, selected)
            for i in np.linspace(0, len(keys) - 1, 97, dtype=int):
                winner, conf, base = scalar(
                    w.forecasts[i].tolist(), w.observed[i].tolist(), w.k, int(q[i]), int(answer[i])
                )
                check(
                    winner == keys[i]
                    and isclose(conf, probs[i], rel_tol=1e-11)
                    and base == simple[i],
                    "scalar score",
                )
                checked += 1
        check(np.array_equal(actions["stop"], observe(w, actions["copy"])[0]), "copied reading")
    print("Explicit likelihood and vote checks:", checked)


def replay(results, level):
    # Re-score all main decisions by intersections rather than using events().
    count = 0
    for name in TEST:
        w = draw(name)
        actions, _ = choose(w.forecasts, w.observed, w.lineage, stream(name, 2))
        for arm, a in actions.items():
            winner, p, base = decisions(w, a)
            for gate, choice in (
                ("common", np.where(100 * p >= level, winner, -1)),
                ("simple", base),
            ):
                s = results["outcomes"][name]["main"][gate][arm]["all"]
                present = w.truth >= 0
                t = int(((choice == w.truth) & present).sum())
                count += len(choice)
                check(t == s["correct"] and t + s["wrong"] == int((choice >= 0).sum()), "published")
                check(s["outside"] == int(((choice >= 0) & ~present).sum()), "outside")
                check(s["n"] == len(choice) == t + s["wrong"] + s["abstain"], "denominator")
                check(s["cost"] == int((a != STOP).sum()), "cost")
                check(s["positive"] == int(present.sum()), "positive")
                stop = results["outcomes"][name]["main"][gate]["stop"]["all"]
                check(
                    t - stop["correct"] == s["recovered"] + s["fixed"] - s["lost"] - s["spoiled"],
                    "transitions",
                )
    print("Independent counts from individual scored assignments:", count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", action="store_true")
    args = parser.parse_args()
    counterexample()
    validate(CAL if args.calibration else CAL + TEST)
    if not args.calibration:
        import json

        replay(
            json.loads((ROOT / "results.json").read_text()),
            json.loads((ROOT / "freeze.json").read_text())["level"],
        )
