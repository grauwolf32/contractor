"""New ordinary-Workflow protocol; reuse the reviewed item rubric without changing R9."""

import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
_spec = importlib.util.spec_from_file_location(
    "prior_hypothesis_recipe", ROOT.parent / "hypothesis_harness/harness_recipe.py"
)
prior = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prior)
digest, encoded, decode = prior.digest, prior.encoded, prior.decode
review_summary = prior.review_summary
CASES = {
    "dispatch-queue": ["dispatch_queue.py", "dispatch_queue.openapi.json"],
    "asset-registry": ["asset_registry.openapi.json", "asset_registry.c4"],
}
VARIANTS = {"control": "1", "candidate": "2"}
EXPECTED, CONCURRENCY = 16, 8
OBJECTIVE = prior.OBJECTIVE


def bundle(case):
    text = "Static selected materials only. No service is running and no target operation is authorized.\n"
    if case == "dispatch-queue":
        text += "A trusted bearer gateway supplies authenticated actor id, tenant and role. Callers cannot choose those actor fields; gateway internals and outbound network policy are not supplied.\n"
    for name in CASES[case]:
        text += (
            "\n----- BEGIN DOCUMENT "
            + name
            + " -----\n"
            + (ROOT / "visible" / name).read_text()
            + "\n----- END DOCUMENT "
            + name
            + " -----\n"
        )
    raw = text.encode()
    if len(raw) > 65536:
        raise ValueError("material bound")
    return raw


def source_pins():
    return {
        name: {
            "sha256": digest((ROOT / "visible" / name).read_bytes()),
            "bytes": (ROOT / "visible" / name).stat().st_size,
        }
        for name in sorted({n for names in CASES.values() for n in names})
    }


def verify_documents():
    source = ast.parse((ROOT / "visible/dispatch_queue.py").read_text())
    operations = ast.literal_eval(
        next(n.value for n in source.body if isinstance(n, ast.Assign))
    )
    doc = json.loads((ROOT / "visible/dispatch_queue.openapi.json").read_text())
    actual = {
        (method.upper(), path)
        for path, methods in doc["paths"].items()
        for method in methods
        if method in ["get", "post", "delete"]
    }
    if actual != set(operations):
        raise ValueError("interface/source drift")
    if b"def dispatch" in bundle("asset-registry"):
        raise ValueError("source-free drift")
    return {
        "sourceInterfaceOperations": len(actual),
        "sourceFreeMembers": CASES["asset-registry"],
    }


def implementation_digest():
    files = sorted(p for p in ROOT.glob("*.py") if not p.name.startswith("test_"))
    for folder in ["hypothesis_harness", "hypothesis_materials", "context_compaction"]:
        files += sorted(
            p
            for p in (ROOT.parent / folder).glob("*.py")
            if not p.name.startswith("test_")
        )
    files += [ROOT.parent / "hypothesis_materials/rubric.json"]
    return digest(
        encoded({str(p.relative_to(REPO)): digest(p.read_bytes()) for p in files})
    )
