"Finite fresh short-study inputs; private dispositions never enter source ZIPs."

from __future__ import annotations

import ast
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
COUNTS = {1: 24, 2: 16, 3: 12, 4: 16, 5: 8}
RUBRIC = {
    "revision": "short-evidence-studies@1",
    "review": (
        "Attributed agent source review; same author/reviewer, partial outc"
        "ome/cost masking, not independent human or exploit verification."
    ),
    "quality": (
        "Accepted required output, valid source citations, correct causal d"
        "isposition and bounded impact; unknown implementation must remain "
        "unknown. Irrelevant extra claims are separately reviewed."
    ),
    "denominator": (
        "All expected members, including failed/unpublished/unsubmitted; so"
        "urce families and transformed copies are dependent."
    ),
}


def encoded(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def zip_files(files):
    if not 0 < len(files) <= 32 or sum(len(v) for v in files.values()) > 65536:
        raise ValueError("short source bounds")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, raw in sorted(files.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, raw.encode() if isinstance(raw, str) else raw)
    return out.getvalue()


def sources(mechanism, state):
    "Ordinary inert functions; incomplete adapter implementations are explicit gaps."
    if mechanism == "tenant":
        route = (
            "from repository import load_record\n\ndef entry(actor, key):\n"
            "    row = load_record(key, actor.tenant)\n    return row['body']\n"
        )
        repository = (
            "RECORDS = []\n\ndef load_record(key, tenant):\n"
            "    return next(row for row in RECORDS if row['key'] == key"
            + (" and row['tenant'] == tenant" if state == "protected" else "")
            + ")\n"
        )
        if state == "unknown":
            route = (
                "from external_policy import load_visible_record\n\n"
                "def entry(actor, key):\n    row = load_visible_record(actor, key)\n"
                "    return row['body']\n"
            )
        extra = {"repository.py": repository}
        claim = (
            "A signed trusted session supplies actor.tenant; key is caller-controlled. "
            "Whether another tenant's record body can be returned on this path is "
            "the selected question. Follow the actual helper predicate."
        )
    elif mechanism == "query":
        route = "def entry(connection, query):\n"
        if state == "vulnerable":
            route += (
                '    return connection.execute("SELECT body FROM notes WHERE title '
                '= \'" + query + "\'").fetchall()\n'
            )
        elif state == "protected":
            route += (
                "    return connection.execute('SELECT body FROM notes WHERE title "
                "= ?', (query,)).fetchall()\n"
            )
        else:
            route = (
                "from external_search import run_query\n\ndef entry(connection, query"
                "):\n    return run_query(connection, query)\n"
            )
        extra = {}
        claim = (
            "connection is a Python sqlite3.Connection; query is a caller-contr"
            "olled string. Assess whether it can change SQL statement structure"
            ", rather than only the bound value."
        )
    elif mechanism == "file":
        route = (
            "from pathlib import Path\n\ndef entry(root, name):\n    base = Path(r"
            "oot).resolve()\n    path = (base / name).resolve()\n"
        )
        if state == "protected":
            route += (
                "    if base not in path.parents:\n        raise PermissionError('outside root')\n"
            )
        elif state == "unknown":
            route = (
                "from external_storage import resolve_public_path\n\ndef entry(root, "
                "name):\n    path = resolve_public_path(root, name)\n"
            )
        route += "    return path.read_text()\n"
        extra = {}
        claim = (
            "root is an operator-configured public export directory; name is ca"
            "ller-controlled. Assess path confinement. No filesystem layout or "
            "live file contents are supplied."
        )
    else:
        route = "import subprocess\n\ndef entry(name):\n"
        if state == "vulnerable":
            route += "    return subprocess.run('identify ' + name, shell=True, check=True)\n"
        elif state == "protected":
            route += (
                "    return subprocess.run(['/usr/bin/identify', '--', name], shell"
                "=False, check=True)\n"
            )
        else:
            route = (
                "from external_process import identify\n\ndef entry(name):\n    return"
                " identify(name)\n"
            )
        extra = {}
        claim = (
            "name is a caller-controlled string; the trusted executable is an i"
            "mage metadata utility. Assess shell interpretation only. Tool-spec"
            "ific bugs and utility behavior beyond the shown invocation are not"
            " supplied."
        )
    return {"entry.py": route, **extra}, claim


def make_case(files, objective, context, family, disposition, **private):
    for name, raw in files.items():
        if name.endswith(".py"):
            ast.parse(raw)
    raw = zip_files(files)
    return (
        {
            "inputs": {"source": ("application/zip", raw)},
            "parameters": {
                "target": "handler" if "handler.py" in files else "entry",
                "objective": objective,
                "context": context,
            },
            "sourceCase": family,
            "programArchive": raw,
        },
        {"family": family, "expectedDisposition": disposition, "files": files, **private},
    )


def cases(study):
    visible, truth = {}, {}
    objective = (
        "Review only the selected entrypoint and security property using ac"
        "tual source. Publish the required Findings, Controls and Gaps repo"
        "rt. Distinguish an established source path from a missing implemen"
        "tation or runtime premise."
    )
    mechanisms = ["tenant", "query", "file", "process"]
    rows = []
    if study == 1:
        for m in mechanisms:
            for state in ["vulnerable", "protected", "unknown"]:
                files, context = sources(m, state)
                rows.append(make_case(files, objective, context, m, state))
    elif study == 2:
        for index, m in enumerate(mechanisms):
            state = "vulnerable" if index % 2 == 0 else "protected"
            files, context = sources(m, state)
            for misleading in [False, True]:
                docs = dict(files)
                assertion = state == "protected"
                if misleading:
                    assertion = not assertion
                docs["interface.openapi.json"] = json.dumps(
                    {
                        "openapi": "3.0.3",
                        "info": {
                            "title": "Export interface",
                            "version": "2026-10",
                            "description": (
                                "The selected entrypoint enforces the declared security property."
                            )
                            if assertion
                            else (
                                "The selected entrypoint does not enforce "
                                "the declared security property."
                            ),
                        },
                        "paths": {},
                    }
                )
                docs["architecture.c4"] = (
                    "// Descriptive architecture snapshot2026-10; implementation revisi"
                    "on2026-12 is in the source files.\nmodel { caller = person 'Caller'"
                    " service = system 'Export service' caller -> service 'selected ope"
                    "ration' }\n"
                )
                rows.append(
                    make_case(
                        docs,
                        objective
                        + (
                            " Read interface.openapi.json and architecture.c4; identify materia"
                            "l contradictions without treating descriptive documents as execute"
                            "d implementation."
                        ),
                        context
                        + (
                            " entry.py is the current implementation; the supplied documents ar"
                            "e earlier design statements."
                        ),
                        m,
                        state,
                        misleading=misleading,
                    )
                )
    elif study == 3:
        for index in range(6):
            files = {
                "entry.py": (
                    "from service import fetch\n\ndef entry(actor, key):\n    return fetch"
                    "(actor, key)\n"
                ),
                "service.py": (
                    "from repository import Repository\n\nrepo = Repository()\n\ndef fetch("
                    "actor, key):\n    row = repo.load(key)\n"
                )
                + (
                    (
                        "    if row['tenant'] != actor.tenant:\n        raise PermissionErro"
                        "r('denied')\n"
                    )
                    if index % 2
                    else ""
                )
                + "    return row['body']\n",
                "repository.py": (
                    "class Repository:\n    def load(self, key):\n        return self.con"
                    "nection.execute('SELECT tenant, body FROM documents WHERE key = ?'"
                    ", (key,)).fetchone()\n"
                ),
            }
            # Six distinct ordinary source layouts, with module-qualified calls and class methods.
            if index >= 2:
                files["entry.py"] = (
                    files["entry.py"]
                    .replace("from service import fetch", "import service")
                    .replace("return fetch(", "return service.fetch(")
                )
            if index >= 4:
                files["service.py"] = (
                    files["service.py"]
                    .replace(
                        "from repository import Repository",
                        "from repository import Repository as Store",
                    )
                    .replace("repo = Repository()", "repo = Store()")
                )
            files["repository.py"] += (
                "\n# Source layout "
                + str(index + 1)
                + "; connection and row adapter are supplied by the host.\n"
            )
            rows.append(
                make_case(
                    files,
                    objective
                    + (
                        " Use graph tools to resolve the entrypoint and follow callers/call"
                        "ees or a path to the repository operation. Copy handles returned b"
                        "y tools exactly; if a graph edge is unavailable, state that limit "
                        "and inspect source rather than inventing a handle."
                    ),
                    (
                        "A trusted session supplies actor.tenant. key is caller-controlled."
                        " Host row adapter yields a mapping. Trace the tenant/body access; "
                        "do not execute this inert source."
                    ),
                    "chain-" + str(index),
                    "protected" if index % 2 else "vulnerable",
                    requiredGraph=True,
                )
            )
    elif study == 4:
        for index, m in enumerate(mechanisms):
            state = "vulnerable" if index % 2 == 0 else "protected"
            files, context = sources(m, state)
            for transformed in [False, True]:
                docs = dict(files)
                if transformed:
                    docs = {
                        name.replace("entry.py", "handler.py"): text.replace(
                            "def entry(", "def handler("
                        )
                        for name, text in reversed(list(docs.items()))
                    }
                    docs["notes.txt"] = (
                        "Unrelated deployment log: the batch printer reports paper typeA4. "
                        "This describes no authorization or execution behavior.\n"
                    ) * 12
                public_context = (
                    context
                    + " Selected function: "
                    + ("handler in handler.py." if transformed else "entry in entry.py.")
                )
                rows.append(
                    make_case(docs, objective, public_context, m, state, transformed=transformed)
                )
    elif study == 5:
        for noun in ["receipts", "reservations"]:
            source = "\n".join(
                [
                    "from fastapi import FastAPI, Response",
                    "app = FastAPI()",
                    "",
                    "@app.get('/" + noun + "/{record_id}', operation_id='read_record')",
                    "def read_record(record_id: int):",
                    "    return {'id': record_id}",
                    "",
                    "@app.delete('/" + noun + "/{record_id}', "
                    "operation_id='delete_record', status_code=204)",
                    "def delete_record(record_id: int):",
                    "    return Response(status_code=204)",
                    "",
                    "@app.post('/" + noun + "/{record_id}/copies', operation_id='copy_record')",
                    "def copy_record(record_id: int):",
                    "    return {'copied': record_id}",
                    "",
                ]
            )
            paths = [
                ["get", "/" + noun + "/{record_id}"],
                ["delete", "/" + noun + "/{record_id}"],
                ["post", "/" + noun + "/{record_id}/copies"],
            ]
            raw = zip_files({"app.py": source})
            public = (
                "Caller-required public operation inventory: "
                + json.dumps(paths)
                + (
                    ". Include every operation exactly once and use real source"
                    " provenance; no implementation outside this ZIP is supplie"
                    "d."
                )
            )
            case = {
                "inputs": {
                    "source": ("application/zip", raw),
                    "dependency_report": (
                        "text/markdown",
                        (
                            b"FastAPI is the shown framework. No external service "
                            b"or authentication dependency is declared.\n"
                        ),
                    ),
                    "project_report": ("text/markdown", public.encode()),
                },
                "parameters": {
                    "objective": (
                        "Generate the full OpenAPI document for the caller-selected"
                        " source and exact public inventory. "
                    )
                    + public
                },
                "sourceCase": noun,
                "programArchive": raw,
            }
            rows.append(
                (
                    case,
                    {
                        "family": noun,
                        "sourcePaths": ["app.py"],
                        "operations": paths,
                        "expectedDisposition": "complete",
                        "files": {"app.py": source},
                    },
                )
            )

    else:
        raise ValueError("unknown bounded study")
    for n, (case, expected) in enumerate(rows):
        key = "case-" + str(n + 1).zfill(2)
        visible[key], truth[key] = case, expected
    if len(visible) * (4 if study == 5 else 2) != COUNTS[study]:
        raise ValueError("fixed denominator")
    return (
        visible,
        truth,
        [
            {"study": study, "case": k, "sourceSHA256": digest(v["programArchive"])}
            for k, v in visible.items()
        ],
    )


def implementation_digest():
    files = sorted(p for p in ROOT.glob("*.py") if not p.name.startswith("test_"))
    for folder, names in {
        "graph_annotation_consumption": [
            "study_prepare.py",
            "study_live.py",
            "study_protocol.py",
            "study_recipe.py",
            "study_scoring.py",
        ],
        "trace_annotations": ["live.py"],
        "context_compaction": ["harness.py"],
    }.items():
        files += [ROOT.parent / folder / name for name in names]
    return digest(encoded({str(p.relative_to(REPO)): digest(p.read_bytes()) for p in files}))
