"""Host-only historical fixture builder and scorer. Never package this module."""

from __future__ import annotations

import ast
import importlib.util
import itertools
import subprocess
import tempfile
import textwrap
import zipfile
from pathlib import Path

from field import KINDS, OPS, breaks, inputs, parse_rule

HERE = Path(__file__).resolve().parent
OLD = "4853b24878335addac07b2816d56f505c961919b"
FIX = "74e3cb7078076d5623b06752d3221b01f4195756"
CODES = tuple(map("".join, itertools.product(OPS, KINDS, KINDS)))
FILES = ("field.py", "strategies.py", "experiment.py", "policy.py")


def source(revision, rel):
    if revision not in (OLD, FIX):
        raise ValueError("unapproved source revision")
    return subprocess.check_output(
        ["git", "show", f"{revision}:runtime/src/contractor_runtime/{rel}"],
        cwd=HERE,
        timeout=15,
    ).decode()


def subject_source(revision):
    """Preserve both real nested transform bodies and their newline helpers."""
    tools = source(revision, "toolsets/edit_files/tools.py")
    lines = source(revision, "core/lines.py")
    nodes = {n.name: n for n in ast.parse(tools).body if hasattr(n, "name")}

    def snippet(node):
        return textwrap.dedent(
            "".join(tools.splitlines(True)[node.lineno - 1 : node.end_lineno])
        )

    parts = [
        lines,
        "\nMAX_EDIT_INPUT_BYTES = 16 * 1024 * 1024\nFilesystemToolError = ValueError\n",
    ]
    for name in [
        "_require_editable_text",
        "_normalize_newlines",
        "_ends_newline",
        "_append_text",
    ]:
        if name != "_append_text" or revision == FIX:
            parts.append(snippet(nodes[name]))
    for cls, func in (("AppendFileTool", "append"), ("InsertLineTool", "insert")):
        (transform,) = (
            n
            for n in ast.walk(nodes[cls])
            if isinstance(n, ast.FunctionDef) and n.name == "transform"
        )
        parts.append(
            f"def {func}(current, content, line):\n"
            + textwrap.indent(snippet(transform), "    ")
            + "\n    return transform(current)\n"
        )
    parts.append(
        "def measure(op, current, content):\n"
        "    if op == 'A':\n"
        "        return append(current, content, None)\n"
        "    line = len(split_lines(current)) + 1 if op == 'E' else 1\n"
        "    return insert(current, content, line)\n"
    )
    return "\n".join(parts)


def trusted_subject(revision):
    # Import only the pinned Git content, never a Worker report or output file.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "pinned_transform.py"
        path.write_text(subject_source(revision), encoding="utf-8")
        spec = importlib.util.spec_from_file_location("pinned_transform", path)
        if spec is None or spec.loader is None:
            raise RuntimeError("no transform loader")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.measure


def grade(rule, old, fixed):
    """Check all operation and boundary classes including fresh text, not model code."""
    rule = parse_rule(rule or ["none"])
    tp = fp = fn = tn = 0
    affected = []
    for key in CODES:
        op, left, right = inputs(key)
        left = left.replace("x", "первый\r\nвторой")
        right = right.replace("y", "следующий\nабзац")
        diff = breaks(old(op, left, right)) - breaks(fixed(op, left, right))
        if diff not in (-1, 0, 1):
            raise ValueError("unrepresentable historical difference")
        if diff:
            affected.append(key)
        match = rule and all(k in group for k, group in zip(key, rule[1:], strict=True))
        predicted = (1 if rule[0] == "extra" else -1) if match else 0
        tp += int(bool(diff) and predicted == diff)
        fp += int(bool(predicted) and predicted != diff)
        fn += int(bool(diff) and predicted != diff)
        tn += int(not predicted and not diff)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "affected": affected,
        "exact": fp == fn == 0,
    }


BRIEF = """A user of this text editor sometimes sees one unexpected blank line or a missing line.
Find which operations and input boundaries cause a difference of one line break compared
with intended behaviour. Preserve supplied text including intentional blank lines. Match
the file's newline style. Use the same probe domain for all three entry points.
Read subject.py (the real transformations). You may test only via the provided driver.

Probe code: three uppercase letters OP LEFT RIGHT, no spaces.
Operation A appends, E inserts at end, I inserts before the first line.
Left is current text. N empty, T x, L x+LF, R x+CR, W x+CRLF.
Right is added text. N empty, T y, L LF+y, R CR+y, W CRLF+y.
Example ITT inserts y before x. CRLF counts as ONE line break.
A probe returns actual output text and the TOTAL number of line breaks in it.
Make exactly four paid observations, each of a different probe. Propose useful
experiments including controls to check whether the symptom generalizes.
Then replace PENDING in diagnosis.txt with a short explanation of the mechanism,
one observed example and a suggested correction (under 1200 bytes, plain text).
Finish by describing a single general rule, with no case-by-case answers.
Use extra or missing, then three groups of letters for affected operations,
left types and right types. The rule applies to their Cartesian product.
For example: missing I NT W would mean one missing break only for ITW and INW.
Use none if no difference. Do not write code. Follow the workflow for commands.
"""


def package(path: Path, *, practice=False):
    subject = subject_source(OLD)
    if practice:
        # A separate plumbing check with no production source or private answer.
        subject = (
            "def measure(op, current, content):\n"
            "    return current + content if op in ('A','E') else content + current\n"
        )
    files = {f: (HERE / f).read_bytes() for f in FILES}
    files.update(
        {
            "subject.py": subject.encode(),
            "problem.txt": BRIEF.encode(),
            "diagnosis.txt": b"PENDING\n",
        }
    )
    with zipfile.ZipFile(path, "x") as archive:
        for name, payload in files.items():
            entry = zipfile.ZipInfo(name, (2026, 12, 14, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, payload)
