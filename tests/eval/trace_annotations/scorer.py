"""Strict structural annotation evidence; semantics require attributed review.

This evaluator reuses the Runtime's canonical comment, declaration, overlay and
diff owners. It deliberately gives report mentions no annotation credit.
"""

from __future__ import annotations

import io
import zipfile
from bisect import bisect_right
from pathlib import PurePosixPath

from contractor_runtime.core.lines import split_lines
from contractor_runtime.projectfs.config import WorkspaceLimits
from contractor_runtime.projectfs.overlay import _workspace_diff, decode_workspace_state
from contractor_runtime.projectfs.paths import normalize_project_path, parent_paths
from contractor_runtime.projectfs.storage import ManagedWorkspaceTree
from contractor_runtime.toolsets.common.annotation_syntax import canonical_annotation
from contractor_runtime.toolsets.common.annotation_targets import parse_annotation_targets
from contractor_runtime.toolsets.common.source_languages import (
    Language,
    detect_language,
    load_parser,
)

LIMITS = WorkspaceLimits(512, 2 << 20, 2 << 20, 256 << 10)
MAX_ANNOTATIONS = 512


def source_tree(raw: bytes) -> ManagedWorkspaceTree:
    if len(raw) > 1 << 20:
        raise ValueError("evaluation source ZIP bound")
    tree = ManagedWorkspaceTree()
    with zipfile.ZipFile(io.BytesIO(raw)) as source:
        rows = source.infolist()
        if len(rows) > 256 or sum(r.file_size for r in rows) > 1 << 20:
            raise ValueError("evaluation source inventory bound")
        for row in rows:
            name = normalize_project_path(row.filename, allow_root=False)
            if row.is_dir() or name in tree.paths() or row.file_size > LIMITS.max_file_bytes:
                raise ValueError("unsupported or repeated source ZIP member")
            if row.external_attr >> 16 & 0o170000 == 0o120000:
                raise ValueError("source ZIP symlink")
            text = source.read(row).decode("utf-8", errors="strict")
            tree.text_files[name] = text
            tree.directories.update(parent_paths(name))
    return tree


def declarations(path: str, text: str):
    language = detect_language(path, header=Language.C)
    if language is None:
        raise ValueError("changed non-source file")
    parser = load_parser(language)
    parsed = parse_annotation_targets(parser, text.encode(), language)
    if parsed.parse_error:
        raise ValueError("source parse error")
    return language, parser, parsed.targets


def expected_nodes(before: ManagedWorkspaceTree, expected: list[dict]) -> set[tuple]:
    result = set()
    for row in expected:
        path = str(PurePosixPath(row["file"].lstrip("/")))
        _, _, targets = declarations(path, before.text_files[path])
        candidates = [
            t
            for t in targets
            if t.name == row["function"]
            and ("definitionLine" not in row or t.definition_line == row["definitionLine"])
        ]
        if len(candidates) != 1:
            raise ValueError("private expected declaration missing or ambiguous")
        result.add((path, row["function"], candidates[0].definition_line))
    return result


def _canonical_lines(text: str, language: Language) -> dict[int, str]:
    result = {}
    for index, line in enumerate(split_lines(text), 1):
        indent = line[: len(line) - len(line.lstrip(" \t"))]
        if canonical_annotation(line, indent, language, index):
            result[index] = line
    return result


def _observed_comments(parser, text: str) -> set[int]:
    pending = [parser.parse(text.encode()).root_node]
    comments = set()
    visited = 0
    while pending:
        node = pending.pop()
        visited += 1
        if visited > 100000:
            raise ValueError("syntax tree bound")
        if "comment" in node.type and node.start_point.row == node.end_point.row:
            comments.add(node.start_point.row + 1)
        pending.extend(node.children)
    return comments


def inspect_annotations(
    before: ManagedWorkspaceTree,
    after: ManagedWorkspaceTree,
    target: str,
    expected: list[dict[str, str]],
) -> dict:
    if before.directories != after.directories or set(before.text_files) != set(after.text_files):
        raise ValueError("added/deleted source paths")
    annotations = []
    errors = []
    for path, original in sorted(before.text_files.items()):
        updated = after.text_files[path]
        if updated == original:
            continue
        language, parser, targets = declarations(path, updated)
        if _canonical_lines(original, language):
            raise ValueError("preannotated source is not an independent fresh case")
        canonical = _canonical_lines(updated, language)
        actual_comments = _observed_comments(parser, updated)
        if len(canonical) + len(annotations) > MAX_ANNOTATIONS:
            raise ValueError("annotation inventory bound")
        # Removing only admitted new canonical comments must recover every byte.
        lines = updated.splitlines(keepends=True)
        stripped = "".join(line for n, line in enumerate(lines, 1) if n not in canonical)
        if stripped != original:
            errors.append({"path": path, "code": "non_annotation_source_change"})
        attached = {}
        for declaration in targets:
            cursor = declaration.insertion_line - 1
            while cursor in canonical and cursor in actual_comments:
                attached.setdefault(cursor, []).append(declaration)
                cursor -= 1
        inserted = sorted(canonical)
        for line, text in canonical.items():
            candidates = attached.get(line, [])
            declaration = candidates[0] if len(candidates) == 1 else None
            # Syntax is owned by canonical_annotation; this only projects its tokens.
            body = text.lstrip().split("@", 1)[1]
            words = body.split()
            fields = dict(word.split("=", 1) for word in words[1:])
            correct_target = words[0] != "trace" or fields["target"] == target
            valid = declaration is not None and correct_target
            if not valid:
                errors.append({"path": path, "line": line, "code": "target_or_attachment"})
            original_line = (
                declaration.definition_line - bisect_right(inserted, declaration.definition_line)
                if declaration
                else None
            )
            annotations.append(
                {
                    "path": path,
                    "line": line,
                    "kind": words[0],
                    "fields": fields,
                    "symbol": declaration.name if declaration else None,
                    "originalDefinitionLine": original_line,
                    "structuralValid": valid,
                }
            )
    expected_locations = expected_nodes(before, expected)
    annotated = {
        (row["path"], row["symbol"], row["originalDefinitionLine"])
        for row in annotations
        if row["structuralValid"]
    }
    trace_tagged = {
        (row["path"], row["symbol"], row["originalDefinitionLine"])
        for row in annotations
        if row["structuralValid"] and row["kind"] == "trace"
    }
    matched = sorted(expected_locations & annotated)
    return {
        "annotations": annotations,
        "structural": bool(annotations) and not errors,
        "errors": errors,
        "expectedLocations": len(expected_locations),
        "matchedLocations": len(matched),
        "locationRecall": len(matched) / max(1, len(expected_locations)),
        "traceTaggedLocationRecall": len(expected_locations & trace_tagged)
        / max(1, len(expected_locations)),
        "matched": [list(v) for v in matched],
        "missing": [list(v) for v in sorted(expected_locations - annotated)],
        "structuralPrecision": sum(r["structuralValid"] for r in annotations)
        / max(1, len(annotations)),
        "semanticStatus": "unscored",
        "limits": (
            "Expected locations are non-exhaustive; extra declarations need source review. "
            "Valid syntax/placement does not prove argument state, "
            "call, validation or sink semantics."
        ),
    }


def score_exports(source_zip: bytes, overlay: bytes, diff: bytes, target: str, expected: list):
    before = source_tree(source_zip)
    after = decode_workspace_state(overlay, before, LIMITS)
    rendered = _workspace_diff(before, after, "", 1 << 20, 0)
    if rendered.truncated or rendered.text.encode() != diff:
        raise ValueError("published diff does not match exact overlay/source")
    return inspect_annotations(before, after, target, expected)
