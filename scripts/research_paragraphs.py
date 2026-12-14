"""Replay closed two-source readings at the L05 limits. Never contact a model."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from research_context import count, decode, require, shape, string, usage
from research_reuse import MAX_CASES, MAX_READS, fact_scores

MAX_LINE = 512 << 10
BUDGET = 16384
ARMS = ("raw", "fragment", "expand")
SIGNAL = re.compile(
    r"\b(?:разниц\w*|разност\w*|сумм\w*|вместе|произведени\w*|кратн\w*|соотношени\w*|"
    r"отношени\w*|доля|процент\w* от|больше|меньше|выше|ниже|превыш\w*|превосход\w*|"
    r"остан\w*|всего|прибав\w*|выч\w*|умнож\w*|делени\w*|удво\w*|на сколько|во сколько|"
    r"сколько раз|одновременно|сочетани\w*|сравн\w*|в обоих|в двух|разрыв\w*|прирост\w*|"
    r"с уч[её]том|отлич\w*)\b",
    re.IGNORECASE,
)
STOP_WORDS = {
    "как",
    "какие",
    "какой",
    "чему",
    "для",
    "или",
    "без",
    "при",
    "все",
    "это",
    "что",
    "сколько",
    "его",
    "число",
    "равна",
    "может",
    "если",
    "всех",
}


def paragraphs(source):
    require(string(source) and len(source.encode()) <= 32768)
    header, body = source.split("\n", 1)
    parts = body.split("\n\n")
    require(string(header) and 1 <= len(parts) <= 32 and all(map(string, parts)))
    return header, parts


def stems(text):
    return {
        word[:5]
        for word in re.findall("[а-яёa-z]{3,}", text.casefold())
        if word not in STOP_WORDS
    }


def choose(parts, phrase):
    """Only the current question and paragraphs participate in selection."""
    require(string(phrase) and len(phrase.encode()) <= 2048)
    words = stems(phrase)
    sets = [stems(p) for p in parts]
    weights = {
        w: math.log(1 + (len(parts) + 0.5) / (0.5 + sum(w in block for block in sets)))
        for w in words
    }
    order = sorted(
        (
            (
                sum(weights[w] for w in sorted(words & block))
                / math.sqrt(len(block) + 10),
                i,
            )
            for i, block in enumerate(sets)
        ),
        reverse=True,
    )
    full = list(range(len(parts)))
    top = order[0][0]
    base = sorted(i for score, i in order if score >= top * 0.5)
    if not top or len(base) > 2:
        base = full
    expanded = base
    if SIGNAL.search(phrase) and base != full:
        # Keep a second paragraph only when it has a distinct, positive match.
        if (
            len(parts) <= 2
            or order[1][0] < top * 0.15
            or order[2][0] >= 0.95 * order[1][0]
        ):
            expanded = full
        else:
            expanded = sorted(i for _, i in order[:2])
    return {"raw": full, "fragment": base, "expand": expanded}


def identity(row, prompt, cap):
    # The complete originals bind the revision even for omitted paragraphs.
    fields = [row["model"], row["first"], row["second"], row["system"], prompt, cap]
    return hashlib.sha256(
        json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def tokens(stats):
    result = usage({"expected_calls": 1, "calls": [stats]})
    require(count(stats.get("input_tokens")) and count(stats.get("output_tokens")))
    require(result["total_tokens"] > 0)
    return result["total_tokens"]


def validate(row):
    shape(
        row, ["model", "system", "first", "second", "selection", "questions", "calls"]
    )
    require(string(row["model"]) and string(row["system"]))
    header, parts = paragraphs(row["first"])
    paragraphs(row["second"])
    questions = row["questions"]
    require(isinstance(questions, list) and 1 <= len(questions) <= MAX_READS)
    for q in questions:
        shape(q, ["before", "phrase", "after", "anchors", "goal"])
        require(all(string(q[k]) for k in ("before", "phrase", "after")))
        require(isinstance(q["anchors"], list) and 1 <= len(q["anchors"]) <= len(parts))
        require(all(count(i) and i < len(parts) for i in q["anchors"]))
        require(
            isinstance(q["goal"], list)
            and len(q["goal"]) == 3
            and all(map(string, q["goal"]))
        )
    initial = tokens(row["selection"])
    require(initial <= BUDGET and row["selection"]["output_tokens"] <= 2048)
    require(
        isinstance(row["calls"], list)
        and len(row["calls"]) <= len(questions) * len(ARMS)
    )
    calls = {}
    for c in row["calls"]:
        shape(c, ["usage", "state", "answer"])
        tokens(c["usage"])
        key = c["usage"]["id"]
        require(
            re.fullmatch("[0-9a-f]{64}", key)
            and key not in calls
            and key != row["selection"]["id"]
        )
        require(c["state"] in ("ok", "length", "schema", "format"))
        require(c["state"] == "ok" or c["answer"] == [None] * 3)
        require(isinstance(c["answer"], list) and len(c["answer"]) == 3)
        require(all(x is None or string(x) for x in c["answer"]))
        calls[key] = c
    return header, parts, initial, calls


def replay(row):
    header, parts, initial, calls = validate(row)
    choices = [choose(parts, q["phrase"]) for q in row["questions"]]
    result = {}
    for arm in ARMS:
        paid = initial
        counts = Counter()
        stopped = None
        seen = set()
        steps = []
        for q, picks in zip(row["questions"], choices, strict=True):
            ids = picks[arm]
            visible = set(q["anchors"]) <= set(ids)
            counts["visible"] += visible
            text = header + "\n" + "\n\n".join(parts[i] for i in ids)
            prompt = (
                q["before"] + q["phrase"] + q["after"] + text + "\n\n" + row["second"]
            )
            bound = len(row["system"].encode()) + len(prompt.encode()) + 128
            cap = min(1536, BUDGET - paid - bound)
            if stopped is None and cap < 96:
                stopped = "budget"
            answer = [None] * 3
            if stopped is None:
                key = identity(row, prompt, cap)
                call = calls.get(key)
                if call is None:
                    stopped = "unknown"
                else:
                    require(key not in seen)
                    seen.add(key)
                    stats = call["usage"]
                    require(
                        stats["input_tokens"] <= bound and stats["output_tokens"] <= cap
                    )
                    paid += tokens(stats)
                    answer = call["answer"]
                    counts["sent"] += 1
                    state = call["state"]
            if stopped:
                state = stopped
            counts[state] += 1
            if state != "unknown":
                counts.update(fact_scores(q["goal"], answer))
                counts["missing_a"] += answer[0] is None
                counts["missing_b"] += answer[1] is None
            steps.append(
                {
                    "indices": ids,
                    "visible": visible,
                    "state": state,
                    "remaining": None if stopped == "unknown" else BUDGET - paid,
                }
            )
        known = stopped != "unknown"
        emitted = counts["correct"] + counts["wrong"]
        result[arm] = {
            "steps": steps,
            "counts": dict(counts),
            "observed_tokens": paid,
            "total_tokens": paid if known else None,
            "recall": counts["correct"] / (2 * len(steps)) if known else None,
            "precision": counts["correct"] / emitted if known and emitted else None,
        }
    return result


def evaluate(stream):
    cases = []
    while raw := stream.readline(MAX_LINE + 1):
        require(len(raw) <= MAX_LINE and len(cases) < MAX_CASES)
        cases.append(replay(decode(raw)))
    require(cases)
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    with parser.parse_args().fixture.open("rb") as stream:
        print(json.dumps(evaluate(stream), ensure_ascii=False))
