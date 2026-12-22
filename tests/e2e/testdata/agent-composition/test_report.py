"""Small synthetic control records exercise the scorer independently of Go."""

import json
import random

import pytest
import report


def records():
    result = []
    for case in report.matrix().values():
        for path in report.PATHS:
            reviewed = path == "checked"
            missing = reviewed and case.get("omit")
            conflict = reviewed and case.get("edit")
            row = {
                "id": case["id"],
                "path": path,
                "offered": {},
                "invoked": [],
                "reads": [],
                "accepted": {},
                "attempts": [],
                "turns": 0,
                "answer": "" if missing else case["key"],
                "publication": "blocked"
                if missing
                else "already_present"
                if conflict
                else "published",
                "reused": not (missing or conflict),
            }
            if row["reused"]:
                row["target"] = "target-v1"
            for role in ["writer", "reader"] if reviewed else ["reader"]:
                names = ["source", "correction"]
                if role == "reader" and reviewed:
                    names += ["draft", "snapshot"]
                tools = ["read_input"] * len(names)
                if role == "writer" and not missing:
                    tools.append("write_memory")
                tools.append("write_text_artifact")
                row["offered"][role] = sorted(set(tools))
                row["invoked"].extend(f"{role}/{tool}" for tool in tools)
                row["turns"] += len(tools) + 1
                row["attempts"].append(f"{role}/1/succeeded")
                row["reads"].extend(
                    {"slot": f"{role}/{slot}", "revision": f"{slot}-v1", "bytes": 4}
                    for slot in names
                )
                if role == "reader":
                    row["accepted"]["report"] = "report-v1"
                else:
                    row["accepted"]["draft"] = "draft-v1"
                    if missing:
                        row["attempts"].append("snapshot/1/interrupted")
                        break
                    row["accepted"]["snapshot"] = "snapshot-v1"
                    row["attempts"].append("snapshot/1/succeeded")
            result.append(row)
    return result


def test_exact_denominators_and_unknown_cost_survive_reordering():
    rows = records()
    scored = report.score(rows)
    random.Random(37).shuffle(rows)
    assert report.score(rows) == scored
    assert scored["assignments"] == 14
    assert scored["pairs"] == {
        "unchanged": 5,
        "unresolved": 1,
        "lost": 1,
        "corrected": 0,
    }
    assert scored["provider_cost_usd"] is None and scored["assignments_with_cost"] == 0
    assert scored["transport_bytes"] is None
    checked = scored["paths"]["checked"]
    assert checked["turns"] == 70 and checked["tools"] == 57
    assert checked["repeated_reads"] == 12 and checked["failed_attempts"] == 1
    assert checked["exact_consumer_copies"] == 5 and checked["delivery_conflicts"] == 1


@pytest.mark.parametrize(
    "damage",
    [
        "absent",
        "outside",
        "duplicate",
        "unoffered",
        "skipped",
        "lost-read",
        "stale",
        "wrong-stage",
        "wrong-row",
        "empty-pin",
        "hidden-failure",
        "invented-delivery",
        "missing-copy",
        "wrong-count",
        "reported-retry",
        "bad-size",
        "stale-reminder",
    ],
)
def test_negative_evidence_cannot_turn_green(damage):
    rows = records()
    current = next(r for r in rows if r["id"] == "changed" and r["path"] == "checked")
    if damage == "absent":
        rows.pop()
    elif damage == "outside":
        current["id"] = "unassigned"
    elif damage == "duplicate":
        rows.append(current)
    elif damage == "unoffered":
        current["offered"]["reader"].remove("read_input")
    elif damage == "skipped":
        current["invoked"].pop()
    elif damage == "lost-read":
        current["reads"].pop()
    elif damage == "stale":
        current["reads"][2]["revision"] = "other"
    elif damage == "wrong-stage":
        current["accepted"]["draft"] = "another"
    elif damage == "wrong-row":
        current["answer"] = "Ink 6"
    elif damage == "empty-pin":
        current["reads"][0]["revision"] = ""
    elif damage == "hidden-failure":
        next(r for r in rows if r["publication"] == "blocked")["attempts"].pop()
    elif damage == "invented-delivery":
        next(r for r in rows if r["publication"] == "already_present")["target"] = (
            "made-up"
        )
    elif damage == "missing-copy":
        current["reused"] = False
    elif damage == "wrong-count":
        current["turns"] -= 1
    elif damage == "reported-retry":
        current["attempts"].append("reader/2/succeeded")
    elif damage == "bad-size":
        current["reads"][0]["bytes"] = 4097
    elif damage == "stale-reminder":
        current["answer"] = "Ink 3"
    with pytest.raises(ValueError):
        report.score(rows)


def test_fragmented_go_events_and_plain_text_match(tmp_path):
    rows = records()
    plain = tmp_path / "plain"
    events = tmp_path / "events"
    with plain.open("w") as log, events.open("w") as wrapped:
        for record in rows:
            text = "    fixture.go:23: " + report.MARKER + json.dumps(record) + "\n"
            log.write(text)
            for part in (text[:30], text[30:]):
                wrapped.write(
                    json.dumps(
                        {
                            "Test": f"{report.SUITE}/{record['path']}",
                            "Action": "output",
                            "Output": part,
                        }
                    )
                    + "\n"
                )
    assert report.score(report.samples([plain])) == report.score(
        report.samples([events], events=True)
    )
    with events.open("a") as out:
        out.write(
            json.dumps(
                {"Test": report.SUITE + "/stock", "Action": "output", "Output": "half"}
            )
            + "\n"
        )
    with pytest.raises(ValueError, match="incomplete"):
        list(report.samples([events], events=True))
    plain.write_bytes(b"x" * 65537)
    with pytest.raises(ValueError, match="oversized"):
        list(report.samples([plain]))


def test_release_report_requires_both_joins_and_all_selected_roots(
    tmp_path, monkeypatch, capsys
):
    package = "github.com/grauwolf32/contractor/tests/e2e"
    events = []

    def event(action, name="", **kwargs):
        events.append({"Package": package, "Action": action, "Test": name, **kwargs})

    roots = {
        report.SUITE: report.PATHS,
        "TestAgentDisputedHandoff": ("resume-false", "resume-true"),
    }
    for root, children in roots.items():
        event("run", root)
        for child in children:
            test = f"{root}/{child}"
            event("run", test)
            for row in records():
                if row["path"] == child:
                    event("output", test, Output=report.MARKER + json.dumps(row) + "\n")
            event("pass", test)
        event("pass", root)
    event("pass")
    path = tmp_path / "go.jsonl"
    monkeypatch.setattr(
        "sys.argv", ["report.py", "--go-report", str(path), "--roots", "|".join(roots)]
    )
    monkeypatch.setattr("sys.path", list(report.sys.path))
    path.write_text("".join(json.dumps(item) + "\n" for item in events))
    report.main()
    assert json.loads(capsys.readouterr().out)["assignments"] == 14
    path.write_text(
        "".join(
            json.dumps(item) + "\n"
            for item in events
            if not item["Test"].endswith("resume-true")
        )
    )
    with pytest.raises(ValueError):
        report.main()
