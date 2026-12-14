"""G32 neutral differential tests. Only the evaluator sees the two implementations."""

import csv
import hashlib
import io
import json
import textwrap
from bisect import bisect_left, bisect_right
from collections import deque
from configparser import ConfigParser, DuplicateOptionError
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from itertools import product


def ranking(lower, upper, item):
    scores = [lower, upper]
    return bisect_left(scores, item), bisect_right(scores, item)


def options(first, second, style):
    key = [second.lower(), second.upper(), second.title()][style]

    def read(strict):
        try:
            ConfigParser(strict=strict).read_string(f"[display]\n{first}=1\n{key}=2")
        except DuplicateOptionError:
            return False
        return True

    return read(False), read(True)


def history(limit, old, arriving):
    def size(cap):
        buf = deque(range(old), maxlen=cap)
        buf.extend(range(arriving))
        return len(buf)

    return size(None), size(limit)


def wrapping(width, left, right):
    message = "L" * left + " " + "R" * right
    return tuple(
        textwrap.wrap(message, width=width, break_long_words=b) for b in (False, True)
    )


def export(separator, symbol, copies):
    alphabet = {"comma": ",", "tab": "\t", "pipe": "|", "quote": '"', "star": "*"}

    def render(quoting):
        output = io.StringIO()
        csv.writer(
            output, delimiter=alphabet[separator], quoting=quoting, escapechar="\\"
        ).writerow(["A" + alphabet[symbol] * copies + "B", "x"])
        return output.getvalue()

    return render(csv.QUOTE_MINIMAL), render(csv.QUOTE_NONE)


def invoice(whole, cents):
    amount = Decimal(whole * 100 + cents) / 100
    return tuple(
        int(amount.quantize(Decimal(1), rounding=r))
        for r in (ROUND_HALF_EVEN, ROUND_HALF_UP)
    )


# A second, independently written expectation checks each pair. The predicates are
# never used in instructions, querying, retranslation, or choice of output.
KEYS = ("red", "blue", "first", "green", "gold", "pink")
DELIMITERS = ("comma", "tab", "pipe")
MAIN = ("rank", "prefs", "history", "wrap")
TRANSFER = ("csv", "invoice")
PANEL = MAIN + TRANSFER
CASES = {
    "rank": (
        "Вставка в рейтинг",
        "Does the insertion position of item in an ascending pair of scores change?",
        {
            "lower": "First score, 0 to 5",
            "upper": "Second score, lower to 6",
            "item": "Incoming score, 0 to 6",
        },
        ((a, b, c) for a, b, c in product(range(6), range(7), range(7)) if a <= b),
        ranking,
        lambda a, b, c: c in (a, b),
    ),
    "prefs": (
        "Чтение настроек",
        "Does acceptance of a two-option INI display section change between reader settings?",
        {
            "first": "First option name, " + ", ".join(KEYS),
            "second": "Second option name, same set as first",
            "style": "Write second lowercase (0), uppercase (1), or title case (2)",
        },
        product(KEYS, KEYS, range(3)),
        options,
        lambda a, b, c: a == b,
    ),
    "history": (
        "Журнал событий",
        "Does the number of retained events change after appending a batch to a history with a requested size limit?",
        {
            "limit": "Requested size, 3 to 8",
            "old": "Events already present, 0 to limit",
            "arriving": "Incoming events, 1 to 5",
        },
        (
            (a, b, c)
            for a, b, c in product(range(3, 9), range(9), range(1, 6))
            if b <= a
        ),
        history,
        lambda a, b, c: b + c > a,
    ),
    "wrap": (
        "Вёрстка текста",
        "Do the resulting lines change between two wrapping policies for two ASCII words separated by one space?",
        {
            "width": "Column limit 3 to 8",
            "left": "Length of first word, 1 to 9",
            "right": "Length of second word, 1 to 9",
        },
        product(range(3, 9), range(1, 10), range(1, 10)),
        wrapping,
        lambda a, b, c: max(b, c) > a,
    ),
    "csv": (
        "Табличный экспорт",
        "Does a CSV row with a repeated symbol in the first field render differently after switching writer settings?",
        {
            "separator": "Field separator, comma, tab or pipe",
            "symbol": "Name of symbol between A and B, comma, tab, pipe, quote or star",
            "copies": "Number of copies of symbol, 1 to 4",
        },
        product(DELIMITERS, (*DELIMITERS, "quote", "star"), range(1, 5)),
        export,
        lambda a, b, c: a == b or b == "quote",
    ),
    "invoice": (
        "Округление счета",
        "Does a displayed whole-unit invoice amount change when the rounding setting changes?",
        {"whole": "Whole units 0 to 21", "cents": "Fractional part in cents, 0 to 99"},
        product(range(22), (0, 10, 49, 50, 51, 75, 99)),
        invoice,
        lambda a, b: a % 2 == 0 and b == 50,
    ),
}
ROWS = {name: tuple(spec[3]) for name, spec in CASES.items()}


def build(name):
    title, goal, fields, _, measure, expected = CASES[name]

    def order(row):
        return hashlib.sha256(f"G32-v1:{name}:{row}".encode()).digest()

    groups = {True: [], False: []}
    for row in sorted(ROWS[name], key=order):
        a, b = measure(*row)
        if (a != b) is not expected(*row):
            raise ValueError(f"{name}: independent oracle disagrees")
        groups[a != b].append(row)
    # Include odd ties and ordinary fractions in each invoice split.
    if name == "invoice":
        ties = [x for x in groups[False] if x[1] == 50]
        others = [x for x in groups[False] if x[1] != 50]
        groups[False] = [row for pair in zip(ties, others) for row in pair]
    samples = []
    for start, end in ((0, 3), (3, 6), (6, 10)):
        samples.extend(
            sorted(groups[True][start:end] + groups[False][start:end], key=order)
        )
    if len(set(samples)) != 20:
        raise ValueError("unbalanced panel")
    before, after = zip(*(measure(*r) for r in samples), strict=True)
    label = [x != y for x, y in zip(before, after, strict=True)]
    values = [dict(zip(fields, r, strict=True)) for r in samples]
    types = {k: "integer" if type(v) is int else "string" for k, v in values[0].items()}
    vocab = {
        "schema": "contractor.research.vocabulary.v1",
        "goal": goal
        + " Explain competing deterministic rules for changed (true) versus same (false). State boundaries and contrasting outcomes when possible. Keep genuinely unknown cases open.",
        "types": types,
        "outcomes": {"changed": True, "same": False},
    }
    records = [{"values": x, "observed": y} for x, y in zip(values, label, strict=True)]
    material = {
        "design": "Differential test of two actual software settings. True means the specified result changed. Infer a rule for the changed cases and its complement.",
        "domains": fields,
        "observations": records[:6],
    }

    menu = {
        "schema": "contractor.research.questions.v1",
        "checks": [
            {
                "id": f"q{i}",
                "channel": "fact",
                "group": name,
                "question": goal + " " + json.dumps(x, sort_keys=True),
                "values": x,
                "outcomes": ["changed", "same"],
            }
            for i, x in enumerate(values[6:12])
        ],
    }
    return {
        "case": {
            "title": title,
            "vocabulary": vocab,
            "fields": fields,
            "material": material,
            "menu": menu,
        },
        "truth": {f"q{i}": v for i, v in enumerate(label[6:12])},
        "holdout": records[12:],
        "pair": [{"values": list(before)}, {"values": list(after)}],
    }
