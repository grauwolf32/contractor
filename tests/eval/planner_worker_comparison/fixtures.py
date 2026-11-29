"""Deterministic offline inputs; never execute source or contact a provider."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

from stress import case_bytes

ROOT = Path(__file__).resolve().parent


def encoded(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def seed(name):
    return json.loads((ROOT / "seeds" / (name + ".json")).read_bytes())


def source_case(functions, *, filename="app.py"):
    case = seed("source-review")
    source = case["inputs"]["source"]["app.py"][:5]
    for i in range(functions):
        source.extend(
            [
                "",
                f"def load_catalog_{i}(db, tenant, item_id):",
                f'    """Read catalog partition {i} for one exact tenant and item."""',
                (
                    f'    return db.execute("SELECT item_id, state FROM catalog_{i} '
                    'WHERE tenant = ? AND item_id = ?", (tenant, item_id))'
                ),
            ]
        )
    case["inputs"]["source"] = {filename: source}
    truth = {
        "constraints": case["task"]["constraints"],
        "expected": {
            "finding": {"path": filename, "line": 5, "kind": "sql_concatenation"},
            "observed": ["unsafe-search"],
            "uncertain": ["lookup-exploitability"],
        },
    }
    return case, truth


def cases():
    from stress import complex_case

    case, truth = source_case(2)
    result = {"source-short": {"stratum": "short", "case": case, "truth": truth}}
    case = seed("api-dependency")
    routes = copy.deepcopy(case["inputs"]["routes"][:2])
    routes += [
        {
            "path": f"/tenants/{{tenant}}/ledger/{i}",
            "method": "get",
            "operationId": f"listTenantLedger{i}",
            "authorization": "tenant",
            "service": f"reporting_{i}",
            "dependency": f"ledger_{i}",
        }
        for i in range(58)
    ]
    case["inputs"]["routes"] = routes
    result["api-control"] = {
        "stratum": "short",
        "case": case,
        "truth": {
            "constraints": case["task"]["constraints"],
            "expected": {
                "operations": [r["operationId"] for r in routes],
                "edges": [[r["service"], r["dependency"]] for r in routes],
                "optional": ["note"],
            },
        },
    }
    result["cross-evidence-long"] = complex_case(
        "cross-evidence-long", seed=503101, versioned=False
    )
    result["versioned-evidence-long"] = complex_case(
        "versioned-evidence-long", seed=503102, versioned=True
    )
    return result


def development_case():
    from stress import complex_case

    return complex_case("development-cross-evidence", seed=507007, versioned=True)


def matrix(protocol):
    rows = [
        {"caseId": identity, "sample": sample, "variantId": arm}
        for identity in protocol["cases"]
        for sample in range(1, protocol["repetitions"] + 1)
        for arm in protocol["arms"]
    ]
    random.Random(protocol["seed"]).shuffle(rows)
    return rows


def verify_lock():
    lock = json.loads((ROOT / "preparation.lock.json").read_bytes())
    if not lock["files"]:
        raise ValueError("Empty preparation closure")
    for name, expected in lock["files"].items():
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError("Preparation source drift")
    for identity, case in cases().items():
        if digest(case_bytes(case["case"])) != lock["cases"][identity]["sha256"]:
            raise ValueError("Prepared case drift")
    return lock
