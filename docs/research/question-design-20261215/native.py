"""Cross-check G40 menus through Server's real NextResearch using a temporary Go overlay."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from choices import digest, first_split, packed, snapshot
from panel import panel, visible
from paths import paths

TEST = r"""
package artifactops
import (
    "encoding/json"
    "os"
    "testing"
    "github.com/grauwolf32/contractor/internal/contracts"
    "github.com/grauwolf32/contractor/internal/contracts/reporting"
)
func TestG40Menus(t *testing.T) {
    var rows []struct { Name, Want string; State, Source json.RawMessage }
    b, err := os.ReadFile(os.Getenv("G40_ROWS"))
    if err != nil { t.Fatal(err) }
    if err := json.Unmarshal(b, &rows); err != nil { t.Fatal(err) }
    if len(rows) < 24 { t.Fatal("missing menus") }
    for _, row := range rows {
        raw, err := NextResearch(doc("application/json",string(row.State)),
            doc("application/json",string(row.Source)),
            contracts.ResearchPolicy{Strategy:"adaptive@1",Mode:"choose",Cutoff:2},
            map[string]contracts.ResearchAction{"observe":{Kind:"observe"}},
            reporting.RunTokenBalance{Version:1,Spent:"0"})
        if err != nil { t.Fatal(row.Name, err) }
        var actual struct { Target string }
        if err := json.Unmarshal(raw, &actual);err != nil { t.Fatal(err) }
        if actual.Target != row.Want { t.Fatalf("%s got %s want %s",row.Name, actual.Target,row.Want) }
    }
    t.Log("verified menus",len(rows))
}
"""


def verify(menus):
    root = Path(__file__).resolve().parents[3]
    rows = []
    for i, c in panel().items():
        source = visible(c)
        for basis, m in menus[i].items():
            state = snapshot(source, m[0], 0)
            checks = state["table"]["checks"][:2]
            for j, q in enumerate(m, 3):
                check = snapshot(source, q, 0)["table"]["checks"][-1]
                check.update(id=f"q{j}", group=f"reading{j}")
                checks.append(check)
            state["menu"] = [
                {"action": "observe", "target": q["id"] + "@1"} for q in checks[2:]
            ]
            state["table"]["checks"] = checks
            state["table"]["menuDigest"] = digest([q["question"] for q in checks])
            state["observations"] = state["observations"][:2]
            for a in state["observations"]:
                a["treeDigest"] = digest(state["table"])
            selected = first_split(m)
            rows.append(
                {
                    "Name": i + basis,
                    "State": state,
                    "Source": source,
                    "Want": "" if selected is None else f"q{selected + 3}@1",
                }
            )
    with TemporaryDirectory() as d:
        folder = Path(d)
        obs = folder / "rows.json"
        obs.write_bytes(packed(rows))
        test = folder / "g40_test.go"
        test.write_text(TEST)
        overlay = folder / "overlay.json"
        overlay.write_bytes(
            packed(
                {"Replace": {str(root / "internal/artifactops/g40_test.go"): str(test)}}
            )
        )
        subprocess.run(
            [
                "go",
                "test",
                "-count=1",
                "-overlay",
                str(overlay),
                "-v",
                "-run",
                "^TestG40Menus$",
                "./internal/artifactops",
            ],
            env=dict(os.environ, G40_ROWS=str(obs)),
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("evidence.json").read_bytes())
    all_paths = paths(panel(), {x["key"]: x for x in data["runs"]})
    verify(
        {
            i: {
                b: all_paths[i + "-" + b + "C"]["menu"]
                for b in "FG"
                if all_paths[i + "-" + b + "C"]["menu"]
            }
            for i in panel()
        }
    )
