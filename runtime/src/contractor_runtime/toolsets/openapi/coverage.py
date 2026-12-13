"""Reconcile declarations in a fixed documentation workspace with an OpenAPI draft.

Never execute application code. Only count direct registrations. Static coverage
is a lower bound and is not a claim about a deployment or its mounted base URL.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any

from tree_sitter import Node, Parser
from tree_sitter_language_pack import downloaded_languages

from contractor_runtime.projectfs.storage import WorkspaceSnapshot
from contractor_runtime.toolsets.common.source_languages import Language, load_parser

METHODS = frozenset(["get", "post", "put", "patch", "delete", "head", "options", "trace"])
MAX_DECLARATIONS = 4096
MAX_SOURCE_BYTES = 32 << 20
MAX_FILE_BYTES = 512 << 10
MAX_GAPS = 12


@dataclass(frozen=True)
class Declaration:
    method: str
    path: str
    file: str
    line: int
    status: str = ""
    required: tuple[str, ...] = ()
    relative: bool = False


@dataclass
class Inventory:
    declarations: list[Declaration] = field(default_factory=list)
    unresolved: int = 0
    truncated: bool = False

    def add(self, item: Declaration) -> None:
        if len(self.declarations) >= MAX_DECLARATIONS:
            self.truncated = True
        elif (
            item.method not in METHODS
            or not item.path.startswith("/")
            or len(item.path) > 512
            or "*" in item.path
            or "?" in item.path
        ):
            self.unresolved += 1
        else:
            self.declarations.append(item)


def _literal(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _python(source: str, file: str, result: Inventory) -> None:
    """Direct FastAPI/Flask application decorators and literal return dictionaries."""
    tree = ast.parse(source)
    apps = {
        stmt.targets[0].id
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id in {"FastAPI", "Flask"}
    }
    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in fn.decorator_list:
            if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
                continue
            method = dec.func.attr
            if method not in METHODS | {"route", "api_route"}:
                continue
            if not isinstance(dec.func.value, ast.Name) or dec.func.value.id not in apps:
                result.unresolved += 1
                continue
            kwargs = {k.arg: k.value for k in dec.keywords}
            path = _literal(dec.args[0] if dec.args else kwargs.get("path"))
            if not path:
                result.unresolved += 1
                continue
            methods = [method]
            if method in {"route", "api_route"}:
                arg = kwargs.get("methods")
                if arg is None:
                    methods = ["get"]
                elif isinstance(arg, (ast.List, ast.Tuple)):
                    methods = [(_literal(el) or "").lower() for el in arg.elts]
                else:
                    result.unresolved += 1
                    continue
            status = "200"
            code = kwargs.get("status_code")
            if isinstance(code, ast.Constant) and type(code.value) is int:
                status = str(code.value)
            elif isinstance(code, ast.Attribute) and (
                match := re.match(r"HTTP_(\d{3})_", code.attr)
            ):
                status = match[1]
            elif code is not None:
                status = ""
            required = ()
            # Infer only unconditional top-level keys, never sample values, nested
            # objects, branch-dependent fields or serializer-written shapes.
            returns = [s for s in ast.walk(fn) if isinstance(s, ast.Return)]
            if (
                len(returns) == 1
                and returns[0] is fn.body[-1]
                and isinstance(returns[0].value, ast.Dict)
                and "response_model" not in kwargs
                and "fastapi" in source
            ):
                keys = returns[0].value.keys
                if len(keys) <= 64 and all(_literal(k) for k in keys):
                    required = tuple(k.value for k in keys)
            for verb in methods:
                result.add(Declaration(verb, path, file, dec.lineno, status, required))


def _text(node: Node | None) -> str:
    return (
        node.text.decode() if node is not None and node.end_byte - node.start_byte <= 1024 else ""
    )


def _string(node: Node) -> str | None:
    if node.type not in ("interpreted_string_literal", "raw_string_literal"):
        return None
    value = _text(node)
    return value[1:-1] if value and "\\" not in value else None


def _go(parser: Parser, source: str, file: str, result: Inventory) -> None:
    """Follow lexical Chi route/group callbacks and method-qualified Go ServeMux patterns."""
    tree = parser.parse(source.encode())
    if tree.root_node.has_error:
        result.unresolved += 1
        return
    uses_router = '"github.com/go-chi/chi' in source or '"github.com/gin-gonic/gin' in source
    stack = [(tree.root_node, "", False, 0)]
    while stack and not result.truncated:
        node, prefix, relative, depth = stack.pop()
        if depth > 128:
            result.unresolved += 1
            continue
        if node.type == "call_expression":
            fn = node.child_by_field_name("function")
            if fn is not None and fn.type == "selector_expression":
                name = _text(fn.child_by_field_name("field"))
                receiver = _text(fn.child_by_field_name("operand")).split(".With(")[0]
                args = node.child_by_field_name("arguments")
                params = [p for p in args.named_children if p.type != "comment"] if args else []
                if name in {"Route", "Group"} and params and params[-1].type == "func_literal":
                    base = _string(params[0]) if name == "Route" else ""
                    if base is None:
                        # Keep a literal suffix, with no assertion about the configured mount.
                        result.unresolved += 1
                        stack.append((params[-1], "", True, depth + 1))
                    elif len(prefix) + len(base) <= 512:
                        stack.append((params[-1], prefix.rstrip("/") + base, relative, depth + 1))
                    else:
                        result.unresolved += 1
                    continue
                if name == "Mount" and uses_router:
                    result.unresolved += 1
                method = name.lower()
                path = None
                if name in {"HandleFunc", "Handle"} and len(params) >= 2:
                    pattern = _string(params[0]) or ""
                    method, _, path = pattern.partition(" ")
                    method = method.lower()
                    if method not in METHODS:
                        result.unresolved += 1
                        continue
                elif name in {"Method", "MethodFunc"} and len(params) >= 3:
                    method = (
                        _string(params[0]) or _text(params[0]).removeprefix("http.Method")
                    ).lower()
                    path = _string(params[1])
                elif (
                    method in METHODS
                    and len(params) >= 2
                    and receiver.split(".")[-1]
                    in {"r", "m", "mux", "router", "routes", "group", "api"}
                    and uses_router
                ):
                    path = _string(params[0])
                else:
                    method = ""
                if method:
                    if not path or not path.startswith("/"):
                        result.unresolved += 1
                        continue
                    full = prefix.rstrip("/") + path
                    full = re.sub(r"\{([\w-]+):[^{}]+\}", r"{\1}", full)
                    full = re.sub(r"/:([\w-]+)(?=/|$)", r"/{\1}", full)
                    result.add(
                        Declaration(method, full, file, node.start_point.row + 1, relative=relative)
                    )
                    continue
        stack.extend(
            (child, prefix, relative, depth + 1) for child in reversed(node.named_children)
        )


def inventory(snapshot: WorkspaceSnapshot) -> Inventory:
    result = Inventory()
    size = 0
    parser = None
    for entry in snapshot.files:
        file = entry.path
        if (
            not file.endswith((".py", ".go"))
            or file.endswith("_test.go")
            or set(file.split("/")[:-1]) & {"vendor", "tests", "testdata", ".venv", "node_modules"}
        ):
            continue
        size += entry.size
        if size > MAX_SOURCE_BYTES or result.truncated:
            result.truncated = True
            break
        if entry.size > MAX_FILE_BYTES:
            result.unresolved += 1
            continue
        try:
            if file.endswith(".py"):
                _python(entry.text, file, result)
            elif any(
                s in entry.text
                for s in ('"net/http"', '"github.com/go-chi/chi', '"github.com/gin-gonic/gin')
            ):
                if parser is None:
                    if "go" not in downloaded_languages():
                        result.truncated = True
                        break
                    parser = load_parser(Language.GO)
                _go(parser, entry.text, file, result)
        except (SyntaxError, RecursionError, ValueError):
            result.unresolved += 1
    return result


def _resolve(document: dict[str, Any], item: Any) -> dict[str, Any]:
    for _ in range(16):
        if not isinstance(item, dict):
            return {}
        if "$ref" not in item:
            return item
        ref = item["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return {}
        item = document
        for piece in ref[2:].split("/"):
            if not isinstance(item, dict):
                return {}
            item = item.get(piece.replace("~1", "/").replace("~0", "~"))
    return {}


def _gap(
    document: dict[str, Any], decl: Declaration, mounted: set[tuple[str, str, str]]
) -> str | None:
    def resolve(x: Any) -> dict[str, Any]:
        return _resolve(document, x)

    if decl.relative:
        if (decl.method, decl.path, decl.file) not in mounted:
            return "missing_mounted_operation_or_source"
        return None
    path = resolve(document["paths"].get(decl.path))
    operation = resolve(path.get(decl.method))
    if not operation:
        return "missing_operation"
    if not operation.get("responses"):
        return "missing_responses"
    if decl.required and decl.status:
        response = resolve(resolve(operation["responses"]).get(decl.status))
        media = resolve(resolve(response.get("content")).get("application/json"))
        schema = resolve(media.get("schema"))
        if not isinstance(schema.get("properties"), dict) or not set(decl.required).issubset(
            schema["properties"]
        ):
            return "missing_response_properties"
        if (
            not isinstance(schema.get("required"), list)
            or not all(isinstance(k, str) for k in schema["required"])
            or not set(decl.required).issubset(schema["required"])
        ):
            return "missing_required_fields"
    return None


def compare(document: dict[str, Any], expected: Inventory) -> dict[str, Any]:
    # Match relative paths only in the declaring source. Grouping by file avoids
    # conflating the same suffix in independently mounted services.
    by_file: dict[str, set[tuple[str, str]]] = {}
    for decl in expected.declarations:
        if decl.relative:
            by_file.setdefault(decl.file, set()).add((decl.method, decl.path))
    mounted = set()
    for path, item in document["paths"].items():
        if not by_file or not isinstance(item, dict):
            continue
        for file in item.get("x-path-files", []):
            for method, suffix in by_file.get(file, ()):
                if path.endswith(suffix) and _resolve(document, item.get(method)).get("responses"):
                    mounted.add((method, suffix, file))
    gaps = []
    total = 0
    for decl in expected.declarations:
        reason = _gap(document, decl, mounted)
        if reason is None:
            continue
        total += 1
        if len(gaps) < MAX_GAPS:
            gaps.append(
                dict(
                    reason=reason,
                    relative=decl.relative,
                    method=decl.method,
                    path=decl.path,
                    file=decl.file[:256],
                    line=decl.line,
                    status=decl.status,
                    required=[k[:80] for k in decl.required[:12]],
                )
            )
    return dict(
        declarations=len(expected.declarations),
        relativeDeclarations=sum(d.relative for d in expected.declarations),
        scope="supported_declarations" if expected.declarations else "unverified",
        gapCount=total,
        gaps=gaps,
        unresolved=expected.unresolved,
        truncated=expected.truncated,
        operations=sum(
            1
            for path in document["paths"].values()
            if isinstance(path, dict)
            for k in path
            if k in METHODS
        ),
    )


@dataclass(frozen=True)
class LintContext:
    """Corroborated paths and exact slash pairs, scoped to one draft."""

    paths: frozenset[str]
    aliases: frozenset[tuple[str, str]]


def lint_context(document: dict[str, Any], expected: Inventory) -> LintContext:
    proven: set[tuple[str, str, str]] = set()
    for decl in expected.declarations:
        if decl.relative:
            continue
        item = _resolve(document, document["paths"].get(decl.path))
        if decl.file in item.get("x-path-files", []) and _resolve(
            document, item.get(decl.method)
        ).get("responses"):
            proven.add((decl.method, decl.path, decl.file))
    return LintContext(
        paths=frozenset(path for _, path, _ in proven),
        aliases=frozenset(
            (method.upper(), path)
            for method, path, file in proven
            if (method, path + "/", file) in proven
        ),
    )


_AMBIGUITY = re.compile(
    r"paths are ambiguous with one another: `([^`]+)` [(]([A-Z]+)[)] and `([^`]+)` [(]([A-Z]+)[)]"
)


def advisory(issue: dict[str, Any], context: LintContext) -> str | None:
    code = issue.get("code")
    if issue["severity"] == 1:
        if code == "oas3-missing-example":
            return "missingExampleWarnings"
        # Spelling in a public contract comes from the implementation. Vacuum
        # can attach these style warnings to the entire paths map.
        if code in ("camel-case-properties", "paths-kebab-case", "path-keys-no-trailing-slash"):
            return "wireNamingWarnings"
    location = issue.get("path")
    if (
        not isinstance(location, list)
        or len(location) != 2
        or location[0] != "paths"
        or not isinstance(location[1], str)
        or location[1] not in context.paths
    ):
        return None
    if issue["severity"] == 0 and code == "no-ambiguous-paths":
        pair = _AMBIGUITY.fullmatch(issue["message"])
        if pair:
            a, method, b, other = pair.groups()
            short, long = sorted((a, b), key=len)
            if (
                method == other
                and location[1] in (a, b)
                and long == short + "/"
                and (method, short) in context.aliases
            ):
                return "registeredSlashPairs"
    return None
