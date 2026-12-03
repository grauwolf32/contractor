"Fresh transfer fixtures; preserve existing grounded-v2/control and item rubric."

import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
_spec = importlib.util.spec_from_file_location(
    "transfer_prior_recipe", ROOT.parent / "hypothesis_workflow/harness_recipe.py"
)
prior = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prior)
digest, encoded, decode = prior.digest, prior.encoded, prior.decode
review_summary, OBJECTIVE = prior.review_summary, prior.OBJECTIVE
CASES = {
    project + "-" + mode: [project + ".openapi.json", project + ".c4"]
    + ([project + ".py"] if mode == "source" else [])
    for project in ["parcel-desk", "sensor-cloud", "archive-vault"]
    for mode in ["source", "docs"]
}
VARIANTS = {"control": "1", "candidate": "2"}
EXPECTED, CONCURRENCY = 24, 8


def bundle(case):
    text = (
        "Selected static materials only;no target service is runnin"
        "g. A separate trusted gateway supplies signed actor id,ten"
        "ant and role. Callers cannot select those actor fields. Ga"
        "teway internals,storage implementations,live traffic and d"
        "ownstream clients are not supplied. Descriptive architectu"
        "re and interface properties require implementation checks "
        "when source is absent.\n"
    )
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
        raise ValueError("bounded transfer material")
    return raw


def source_pins():
    return {
        name: {
            "sha256": digest((ROOT / "visible" / name).read_bytes()),
            "bytes": (ROOT / "visible" / name).stat().st_size,
        }
        for name in sorted({name for names in CASES.values() for name in names})
    }


def verify_documents():
    for project in ["parcel-desk", "sensor-cloud", "archive-vault"]:
        tree = ast.parse((ROOT / "visible" / (project + ".py")).read_text())
        operations = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)))
        doc = json.loads((ROOT / "visible" / (project + ".openapi.json")).read_text())
        actual = {(m.upper(), p) for p, methods in doc["paths"].items() for m in methods}
        if actual != set(operations):
            raise ValueError("public source/interface inventory drift")
        if b"def dispatch" in bundle(project + "-docs"):
            raise ValueError("source-free material contains implementation")
    return {"projects": 3, "sourceStrata": 2, "expected": EXPECTED}


def implementation_digest():
    files = sorted(p for p in ROOT.glob("*.py") if not p.name.startswith("test_"))
    for folder in [
        "hypothesis_workflow",
        "hypothesis_harness",
        "hypothesis_materials",
        "context_compaction",
    ]:
        files += sorted(
            p for p in (ROOT.parent / folder).glob("*.py") if not p.name.startswith("test_")
        )
    files += [ROOT.parent / "hypothesis_materials/rubric.json"]
    return digest(encoded({str(p.relative_to(REPO)): digest(p.read_bytes()) for p in files}))
