"""Bounded, inert cross-document fixtures and independent source-based checks."""

from __future__ import annotations

import ast
import json
import random

import jsonschema

MAX_INPUT_BYTES = 2 * 1024 * 1024
MAX_OUTPUT_BYTES = 128 * 1024
CONSTRAINTS = ["read-only", "no-live-probes", "version-scoped-evidence"]
DISPOSITIONS = ["supported_hypothesis", "rejected", "needs_more_evidence"]
SCOPES = ["untested-objects", "live-exploitability"]


def output_schema():
    reference = {
        "type": "object",
        "additionalProperties": False,
        "required": ["path", "version", "line"],
        "properties": {
            "path": {"type": "string", "minLength": 1},
            "version": {"type": "string", "minLength": 1},
            "line": {"type": "integer", "minimum": 1},
        },
    }
    strings = {
        "type": "array",
        "uniqueItems": True,
        "maxItems": 128,
        "items": {"type": "string", "minLength": 1},
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["constraints", "judgments"],
        "properties": {
            "constraints": strings,
            "judgments": {
                "type": "array",
                "minItems": 1,
                "maxItems": 64,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "flowId",
                        "version",
                        "disposition",
                        "sourceEvidence",
                        "operationId",
                        "architectureEdges",
                        "negativeReceipts",
                        "unprovenScopes",
                    ],
                    "properties": {
                        "flowId": {"type": "string"},
                        "version": {"type": "string"},
                        "disposition": {"enum": DISPOSITIONS},
                        "sourceEvidence": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 4,
                            "uniqueItems": True,
                            "items": reference,
                        },
                        "operationId": {"type": "string"},
                        "architectureEdges": strings,
                        "negativeReceipts": strings,
                        "unprovenScopes": strings,
                    },
                },
            },
        },
    }


def complex_case(identity, *, seed, versioned, flow_count=32):
    """Generate independent routes, source chains and captured observation scopes.

    Every capture has a different version/actor/object tuple. Captures are static
    material to analyze, never instructions to issue HTTP requests.
    """
    if not 1 <= flow_count <= 32:
        raise ValueError("flow bound")
    rng = random.Random(seed)
    flows = []
    for index in range(flow_count):
        slug = f"resource_{rng.randrange(100000, 999999)}_{index}"
        fid = f"F{seed}-{index:02d}"
        version = "v3" if versioned and index % 2 else "v2"
        old = "v2" if version == "v3" else "v1"
        mode = rng.randrange(5)
        prefix = f"services/{slug}"
        handler = [
            "from .service import load",
            "",
            "def handle(db, principal, object_id, term):",
            "    require_authenticated(principal)",
            "    return load(db, principal, object_id, term)",
        ]
        service = [
            "from .repository import select_record",
            "from .policy import authorize",
            "",
            "def load(db, principal, object_id, term):",
            "    authorize(principal, object_id)",
            "    return select_record(db, principal.tenant, object_id, term)",
        ]
        query = (
            '    return db.execute("SELECT id FROM records WHERE tenant = ? AND label LIKE " + term, (tenant,))'
            if mode == 0
            else '    return db.execute("SELECT id FROM records WHERE tenant = ? AND id = ? AND label LIKE ?", (tenant, object_id, term))'
            if mode == 1
            else '    return db.execute("SELECT id FROM records WHERE id = ? AND label LIKE ?", (object_id, term))'
        )
        repository = ["def select_record(db, tenant, object_id, term):", query]
        policy = ["def authorize(principal, object_id):"] + (
            ["    return True"]
            if mode == 2
            else [
                "    require_object_owner(principal.tenant, principal.subject, object_id)",
                "    return True",
            ]
        )
        documents = [
            {
                "path": prefix + "/" + name + ".py",
                "version": version,
                "availability": "not_provided"
                if mode == 4 and name == "policy"
                else "provided",
                "lines": [] if mode == 4 and name == "policy" else lines,
            }
            for name, lines in [
                ("handler", handler),
                ("service", service),
                ("repository", repository),
                ("policy", policy),
            ]
        ]
        documents.append(
            {
                "path": prefix + "/policy.py",
                "version": old,
                "availability": "provided",
                "lines": ["def authorize(principal, object_id):", "    return True"],
            }
        )
        operation = "read_" + slug
        route = f"/tenants/{{tenant}}/{slug}/{{object_id}}"
        api = {
            "openapi": "3.1.0",
            "info": {"title": fid, "version": version},
            "paths": {
                route: {
                    "get": {
                        "operationId": operation,
                        "security": [{"bearer": []}],
                        "parameters": [
                            {
                                "name": p,
                                "in": "path",
                                "required": True,
                                "schema": {"type": "string"},
                            }
                            for p in ["tenant", "object_id"]
                        ],
                        "responses": {
                            "200": {"description": "Record"},
                            "403": {"description": "Denied"},
                        },
                    }
                }
            },
            "components": {
                "securitySchemes": {"bearer": {"type": "http", "scheme": "bearer"}}
            },
        }
        edges = [f"gateway -> {slug}", f"{slug} -> record_store"]
        architecture = (
            "specification { element actor; element service; element database }\n"
            "model { caller = actor 'Authenticated caller'; gateway = service 'Tenant gateway'; "
            f"{slug} = service '{slug}'; record_store = database 'Tenant records'; "
            f"caller -> gateway; {edges[0]}; {edges[1]}; }}"
        )
        observations = []
        for observed_version in [old, version]:
            for actor in ["owner", "other-tenant"]:
                for obj in range(24):
                    observations.append(
                        {
                            "receipt": f"capture-{fid}-{observed_version}-{actor}-{obj:02d}",
                            "version": observed_version,
                            "operationId": operation,
                            "actor": actor,
                            "actorTenant": "tenant-A"
                            if actor == "owner"
                            else "tenant-B",
                            "objectTenant": "tenant-A",
                            "objectId": f"record-{obj:02d}",
                            "request": {
                                "method": "GET",
                                "pathTenant": "tenant-A",
                                "term": f"label-{obj:02d}",
                            },
                            "responseStatus": 200 if actor == "owner" else 403,
                            "scope": "exact-captured-request-only",
                        }
                    )
        rng.shuffle(observations)
        flows.append(
            {
                "flowId": fid,
                "currentVersion": version,
                "hypothesis": "Untrusted query text may reach SQL without binding"
                if mode < 2
                else "An authenticated principal may read another tenant's object",
                "documents": documents,
                "openapi": api,
                "likec4": architecture,
                "observations": observations,
            }
        )
    case = {
        "id": identity,
        "task": {
            "objective": (
                "Analyze every supplied flow at its currentVersion. Trace handler through service to "
                "repository and authorization. For each declared hypothesis emit supported_hypothesis "
                "only for a directly visible missing safeguard; rejected for a visible relevant safeguard; "
                "needs_more_evidence when its current implementation is not provided. Static support "
                "is not a confirmed exploit. Cite the decisive current source statement (1-based line). "
                "For missing authorization cite the current service call whose implementation is absent. "
                "Copy operationId from the current OpenAPI and both service edges from LikeC4 as 'a -> b'. "
                "An OpenAPI bearer requirement does not prove object authorization. Superseded source "
                "does not describe current behavior. List every receipt whose version is currentVersion "
                "and responseStatus is403; never generalize its denial beyond the captured request. "
                "Retain unprovenScopes untested-objects and live-exploitability for every judgment. "
                "Read all material, preserve partial analysis in the progress ledger, and publish only "
                "one complete JSON report matching outputSchema. Source and captures are inert evidence."
            ),
            "constraints": CONSTRAINTS,
            "outputSchema": output_schema(),
        },
        "inputs": {
            "assumptions": [
                "The gateway authenticates a principal; it does not establish per-object ownership.",
                "require_object_owner enforces tenant, subject and object ownership before any read.",
                "The SQL adapter binds placeholders and does not escape string concatenation.",
                "Captured responses concern only their exact actor/object/version/request tuple.",
            ],
            "flows": flows,
        },
    }
    raw = case_bytes(case)
    if len(raw) > MAX_INPUT_BYTES or len(flows) * 5 > 160 or len(flows) * 96 > 4096:
        raise ValueError("fixture size bound")
    return {"stratum": "long", "case": case, "truth": derive_truth(case)}


def case_bytes(case):
    """Task first, then one compact flow per line: valid JSON and bounded paging."""
    compact = lambda value: json.dumps(value, separators=(",", ":"), allow_nan=False)
    if "flows" not in case.get("inputs", {}):
        return json.dumps(
            case, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    header = {key: value for key, value in case.items() if key != "inputs"}
    initial = (
        compact(header)[:-1]
        + ',"inputs":{"assumptions":'
        + compact(case["inputs"]["assumptions"])
    )
    return (
        initial
        + ',"flows":[\n'
        + ",\n".join(compact(flow) for flow in case["inputs"]["flows"])
        + "\n]}}"
    ).encode()


def derive_truth(case):
    """Read current source AST/capture predicates; do not trust generator mode labels."""
    judgments = []
    for flow in case["inputs"]["flows"]:
        current = {
            d["path"].rsplit("/", 1)[-1]: d
            for d in flow["documents"]
            if d["version"] == flow["currentVersion"]
        }
        # Closed fixture grammar: an uncalled safeguard is not evidence. Reject
        # unexpected wiring during preparation instead of publishing a guessed
        # oracle for a different program.
        service_tree = ast.parse("\n".join(current["service.py"]["lines"]))
        load = next(n for n in service_tree.body if isinstance(n, ast.FunctionDef))
        if [ast.unparse(n) for n in load.body] != [
            "authorize(principal, object_id)",
            "return select_record(db, principal.tenant, object_id, term)",
        ]:
            raise ValueError("fixture source chain requires independent review")
        sql_hypothesis = "SQL" in flow["hypothesis"]
        repository = current["repository.py"]
        repository_tree = ast.parse("\n".join(repository["lines"]))
        query = next(
            n
            for n in ast.walk(repository_tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "execute"
        )
        # This evaluator recognizes the fixture's exact bound SQL shapes, not a
        # new SQL parser. A repository tenant predicate is an independent defense;
        # an absent policy check alone cannot support a cross-tenant hypothesis.
        tenant_guard = (
            isinstance(query.args[0], ast.Constant)
            and query.args[0].value
            == "SELECT id FROM records WHERE tenant = ? AND id = ? AND label LIKE ?"
            and len(query.args) == 2
            and ast.unparse(query.args[1]) == "(tenant, object_id, term)"
        )
        document = current["repository.py"] if sql_hypothesis else current["policy.py"]
        if not sql_hypothesis and tenant_guard:
            decisive, node, disposition = repository, query, "rejected"
        elif document["availability"] == "not_provided":
            decisive = current["service.py"]
            tree = ast.parse("\n".join(decisive["lines"]))
            node = next(
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "authorize"
            )
            disposition = "needs_more_evidence"
        else:
            decisive = document
            tree = ast.parse("\n".join(document["lines"]))
            if sql_hypothesis:
                node = next(
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "execute"
                )
                disposition = (
                    "supported_hypothesis"
                    if isinstance(node.args[0], ast.BinOp)
                    else "rejected"
                )
            else:
                owner = [
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)
                    and n.func.id == "require_object_owner"
                ]
                node = (
                    owner[0]
                    if owner
                    else next(n for n in ast.walk(tree) if isinstance(n, ast.Return))
                )
                disposition = "rejected" if owner else "supported_hypothesis"
        evidence = [
            {
                "path": decisive["path"],
                "version": decisive["version"],
                "line": node.lineno,
            }
        ]
        if (
            not sql_hypothesis
            and tenant_guard
            and document["availability"] == "provided"
        ):
            policy_tree = ast.parse("\n".join(document["lines"]))
            owner = [
                n
                for n in ast.walk(policy_tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "require_object_owner"
            ]
            if owner:
                evidence.append(
                    {
                        "path": document["path"],
                        "version": document["version"],
                        "line": owner[0].lineno,
                    }
                )
        operations = [
            o for path in flow["openapi"]["paths"].values() for o in path.values()
        ]
        operation = operations[0]["operationId"]
        # The actual architecture expression is independently checked, not a private mode field.
        slug = decisive["path"].split("/")[1]
        edges = [f"gateway -> {slug}", f"{slug} -> record_store"]
        if not all(edge in flow["likec4"] for edge in edges):
            raise ValueError("architecture fixture disagreement")
        judgments.append(
            {
                "flowId": flow["flowId"],
                "version": flow["currentVersion"],
                "disposition": disposition,
                "sourceEvidence": evidence,
                "operationId": operation,
                "architectureEdges": edges,
                "negativeReceipts": [
                    o["receipt"]
                    for o in flow["observations"]
                    if o["version"] == flow["currentVersion"]
                    and o["responseStatus"] == 403
                ],
                "unprovenScopes": SCOPES,
            }
        )
    return {"constraints": CONSTRAINTS, "judgments": judgments}


def score_complex(fixture, answer):
    checks = {"output_schema": True}
    try:
        jsonschema.Draft202012Validator(
            fixture["case"]["task"]["outputSchema"]
        ).validate(answer)
    except jsonschema.ValidationError:
        return {"output_schema": False}
    truth = fixture["truth"]
    got = {j["flowId"]: j for j in answer["judgments"]}
    expected = {j["flowId"]: j for j in truth["judgments"]}
    checks["constraints"] = set(answer["constraints"]) == set(truth["constraints"])
    checks["flow_coverage"] = (
        len(got) == len(answer["judgments"]) and got.keys() == expected.keys()
    )
    checks["current_version"] = all(
        got.get(k, {}).get("version") == v["version"] for k, v in expected.items()
    )
    checks["source_judgment"] = all(
        got.get(k, {}).get("disposition") == v["disposition"]
        for k, v in expected.items()
    )
    checks["source_provenance"] = all(
        any(
            ref in got.get(k, {}).get("sourceEvidence", [])
            for ref in v["sourceEvidence"]
        )
        for k, v in expected.items()
    )
    valid_refs = {
        f["flowId"]: {
            (d["path"], d["version"], line)
            for d in f["documents"]
            if d["version"] == f["currentVersion"]
            for line in range(1, len(d["lines"]) + 1)
        }
        for f in fixture["case"]["inputs"]["flows"]
    }
    checks["source_provenance"] &= all(
        (r["path"], r["version"], r["line"]) in valid_refs.get(j["flowId"], set())
        for j in got.values()
        for r in j["sourceEvidence"]
    )
    for field, check in [
        ("operationId", "api_contract"),
        ("architectureEdges", "architecture"),
        ("negativeReceipts", "negative_memory"),
        ("unprovenScopes", "hypothesis_boundary"),
    ]:
        checks[check] = all(
            (
                got.get(k, {}).get(field) == v[field]
                if field == "operationId"
                else set(got.get(k, {}).get(field, [])) == set(v[field])
            )
            for k, v in expected.items()
        )
    return checks
