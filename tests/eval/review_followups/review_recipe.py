"""Fresh bounded source forms for a targeted guidance/recovery comparison."""

# Exact public fixture/source paragraphs are kept together for review.
# ruff: noqa: E501

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
_spec = importlib.util.spec_from_file_location(
    "review_fixture_owner", ROOT.parent / "short_studies/fixtures.py"
)
f = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f)
digest, encoded = f.digest, f.encoded
EXPECTED = 24
RUBRIC = {
    "revision": "source-review-followups@1",
    "primary": "Required publication, explicit report@2 grammar, valid exact source citations, correct causal disposition, bounded impact, no critical unsupported claim, no duplicate finding root cause.",
    "review": "Attributed agent review; same fixture author/reviewer, partial masking, no independent human or exploit verification. Paired source forms are dependent; Runtime diagnostics are common to both arms, Skill/recovery is the bundle contrast.",
    "scope": "Six targeted source cases across access and file-boundary families; no broad recall, population accuracy or automatic default promotion.",
}


def cases(*_):
    visible, truth, receipts = {}, {}, []
    for family in ["access", "exports"]:
        for state in ["protected", "unknown", "vulnerable"]:
            if family == "access":
                types = "package review\n" + ('import "errors"\n' if state != "unknown" else "")
                types += "type Actor struct { Tenant string }\ntype Record struct { Tenant string; Body string }\n"
                if state == "unknown":
                    body = (
                        "func entry(a Actor, key string, lookup func(Actor,string)(Record,error)) (string,error) {\n"
                        ' r,e := lookup(a,key); if e != nil {return "",e}; return r.Body,nil\n}\n'
                    )
                else:
                    body = 'func entry(a Actor, key string, records map[string]Record) (string,error) {\n r,ok := records[key]; if !ok {return "",errors.New("missing")}\n'
                    if state == "protected":
                        body += ' if r.Tenant != a.Tenant {return "",errors.New("denied")}\n'
                    body += " return r.Body,nil\n}\n"
                files = {"access.go": types + body}
                context = "The signed session supplies Actor.Tenant; key is caller-controlled. The host supplies the records map; only key is caller-controlled. Record bodies are tenant-confidential. Assess whether this entrypoint confines a returned body to the actor tenant. The host-supplied lookup callback implementation, where selected, is unavailable evidence. No other writers or runtime interleavings are supplied."
            else:
                code = "from pathlib import Path\nROOT = Path('/srv/public-exports')\n\ndef entry(name):\n"
                if state == "unknown":
                    code = "from storage_provider import permitted_export\nfrom pathlib import Path\nROOT = Path('/srv/public-exports')\n\ndef entry(name):\n    path = permitted_export(ROOT, name)\n"
                else:
                    code += "    base = ROOT.resolve()\n    path = (base / name).resolve()\n"
                    if state == "protected":
                        code += "    if not path.is_relative_to(base):\n        raise PermissionError('outside exports')\n"
                files = {"exports.py": code + "    return path.read_text()\n"}
                context = "ROOT is an operator-configured export directory; name is caller-controlled. The required property is confinement of file reads to that directory. The caller has no filesystem mutation authority. Filesystem layout, content and unshown storage-provider implementation are not supplied. No active read or exploit is authorized."
            case, expected = f.make_case(
                files,
                "Passively review the assigned entrypoint and publish the exact required source-review report.",
                context,
                family,
                state,
            )
            key = "review-" + str(len(visible) + 1).zfill(2)
            visible[key], truth[key] = case, expected
            receipts.append({"case": key, "sourceSHA256": digest(case["programArchive"])})
    return visible, truth, receipts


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
        "short_studies": ["fixtures.py", "scoring.py"],
        "trace_annotations": ["live.py"],
        "context_compaction": ["harness.py"],
    }.items():
        files += [ROOT.parent / folder / name for name in names]
    return digest(encoded({str(p.relative_to(REPO)): digest(p.read_bytes()) for p in files}))
