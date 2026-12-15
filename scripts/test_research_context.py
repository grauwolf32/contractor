"""Reproduce the closed table example through the actual summary and cursor owners."""

import asyncio
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import research_context as scoring
import research_paragraphs as paragraphs
import research_reuse as reuse

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "scripts/fixtures/research_context"
sys.path.insert(0, str(ROOT / "runtime/tests"))

from test_hypothesis_result_context import ContextClient, paired_views, reader
from contractor_runtime.toolsets.common.versions import ModelArtifacts
from contractor_runtime.toolsets.run_artifacts.tools import ReadArtifactTool
from fakes.worker_state import WorkerState
from contractor_runtime import shared_config
from contractor_runtime.contracts.codec import decode_private
from contractor_runtime.contracts.shared_config import SharedConfig

sys.path.pop(0)


class Sheet(ContextClient):
    async def read_artifact_metadata(self, ref):
        require_exact = self.context["materials"][ref.name]
        assert require_exact["ref"] == ref.model_dump(exclude_none=True)
        return SimpleNamespace(
            artifact=ref, size=require_exact["size_bytes"], media_type="application/json"
        )

    async def read_artifact(self, ref, *, max_bytes=8 << 20):
        return await super().read_artifact(ref, max_bytes=max_bytes)


def document():
    client = Sheet()
    client.add(1, verdict="supported")
    client.context["observations"][0]["hypothesis"]["statement"] = (
        "One total covers the entire sheet"
    )
    item = client.payloads["result-1"]["items"][0]
    item.update(
        rationale="The first section is complete.",
        tested_conditions=["First section"],
        limitations=["The sheet has no date.", 'There are two rows labelled "Итого".'],
    )
    client.refresh("result-1")
    return client


def redact_cursor(overview):
    for row in overview["observations"]:
        if "readCursor" in row:
            row["readCursor"] = "x" * len(row["readCursor"])
    return overview


async def replay(*, qualified=False):
    config = decode_private(
        SharedConfig, (ROOT / "runtime/tests/testdata/shared-config.json").read_bytes()
    )
    with patch.object(shared_config, "_snapshot", config.snapshot()):
        if not qualified:
            return await read_pair()
        client = document()
        ordinary, restored = await paired_views(client)
        assert len(client.reads) == 3
        assert (
            ordinary["observations"][0]["readCursor"] == restored["observations"][0]["readCursor"]
        )
        pair = json.loads((FIXTURES / "cursor.json").read_text())
        assert pair["baseline"]["overview"] == redact_cursor(ordinary)
        pair["candidate"] = {"overview": redact_cursor(restored)}
        return pair


async def read_pair():
    client = document()
    tool, versions = reader(client)
    overview = await tool()
    row = overview["observations"][0]
    exact = ReadArtifactTool(
        ModelArtifacts(client, versions), WorkerState().metrics, (), cursors=tool._cursors
    )
    full = await exact(cursor=row["readCursor"])
    await exact.close()
    assert full["readCursor"] == row["readCursor"]
    assert full["artifact"] == client.context["materials"]["result-1"]["ref"]
    assert len(client.reads) == 4
    full["readCursor"] = "x" * len(full["readCursor"])
    redact_cursor(overview)
    material = client.context["materials"][row["material_handle"]]
    return {
        "limits": {"tasks": 1, "tokens": 4096, "reads": 4},
        "sources": {
            "task-1": {
                "material_handle": row["material_handle"],
                "artifact": material["ref"],
                "digest": material["digest"],
            }
        },
        "selection": [item["task_id"] for item in client.context["observations"]],
        "goals": [
            {
                "id": "date",
                "task_id": "task-1",
                "revision": "r1",
                "field": "limitations",
                "text": "has no date",
                "answer": "undated",
            },
            {
                "id": "totals",
                "task_id": "task-1",
                "revision": "r1",
                "field": "limitations",
                "text": 'two rows labelled "Итого"',
                "answer": "two",
            },
        ],
        "baseline": {"overview": overview},
        "candidate": {"overview": copy.deepcopy(overview), "reads": {"task-1": full}},
    }


def recorded():
    # Closed accounting control. These are canned responses, not a model trial.
    pair = json.loads((FIXTURES / "cursor.json").read_text())
    pair["candidate"].pop("reads")
    pair["goals"].append({**pair["goals"][0], "id": "missing", "task_id": "task-2"})
    pair["sources"]["task-2"] = pair["sources"]["task-1"]
    for arm, tokens in (("baseline", 80), ("candidate", 90)):
        pair[arm]["judgments"] = {"date": "undated", "totals": "one", "missing": "undated"}
        pair[arm]["publications"] = {"date": "undated", "totals": "one", "missing": None}
        pair[arm]["usage"] = {
            "expected_calls": 2,
            "calls": [
                {
                    "id": "worker-1",
                    "input_tokens": tokens,
                    "output_tokens": 10,
                    "cached_input_tokens": 30,
                    "repeated_input_tokens": 20,
                    "total_tokens": tokens + 10,
                },
                {"id": "compaction-1", "input_tokens": 8, "output_tokens": 2},
            ],
        }
    return pair


class ResearchContextTest(unittest.TestCase):
    def test_pinned_qualification_replay(self):
        pair = asyncio.run(replay(qualified=True))
        self.assertEqual(pair, json.loads((FIXTURES / "qualification.json").read_text()))
        result = scoring.compare(pair)
        a, b = result["baseline"], result["candidate"]
        self.assertEqual((a["evidence"]["visible"], b["evidence"]["visible"]), (1, 2))
        self.assertEqual(b["read_bytes"], 0)
        self.assertEqual(a["publications"], b["publications"])
        self.assertIsNone(b["precision"])
        self.assertIsNone(result["relative_overhead"])

    def test_exact_replay_exposes_clipped_qualification_without_labels(self):
        pair = asyncio.run(replay())
        self.assertEqual(pair, json.loads((FIXTURES / "cursor.json").read_text()))
        report = scoring.compare(pair)
        self.assertEqual(report["baseline"]["evidence"]["clipped"], 1)
        self.assertEqual(report["candidate"]["evidence"]["visible"], 2)
        self.assertEqual(report["candidate"]["publications"]["unknown"], 2)
        self.assertIsNone(report["candidate"]["recall"])
        self.assertIsNone(report["token_delta"])
        self.assertNotIn("undated", json.dumps(pair["baseline"]))
        self.assertNotIn("Итого", json.dumps(report, ensure_ascii=False))
        self.assertEqual(report, scoring.score(FIXTURES / "cursor.json"))

    def test_paired_quality_counts_goals_only_once_and_reconciles_usage(self):
        pair = recorded()
        self.assertEqual(pair, json.loads((FIXTURES / "accounting.json").read_text()))
        result = scoring.compare(pair)
        arm = result["baseline"]
        self.assertEqual(arm["evidence"]["unselected"], 1)
        self.assertEqual(arm["evidence"]["clipped"], 1)
        self.assertEqual(arm["judgments"]["correct"], 2)
        self.assertEqual(arm["publications"], {"correct": 1, "wrong": 1, "absent": 1, "unknown": 0})
        self.assertEqual(arm["recall"], 1 / 3)
        self.assertEqual(arm["precision"], 1 / 2)
        self.assertEqual(arm["usage"]["total_tokens"], 100)
        self.assertEqual(arm["usage"]["input_subsets"]["cached_input_tokens"]["observed"], 30)
        self.assertEqual(result["token_delta"], 10)
        self.assertEqual(result["relative_overhead"], 0.1)
        pair["sources"]["task-2"] = None
        self.assertEqual(scoring.compare(pair)["baseline"]["evidence"]["missing_source"], 1)
        del pair["sources"]["task-2"]
        self.assertEqual(scoring.compare(pair)["baseline"]["evidence"]["unknown"], 1)

    def test_unknowns_are_not_zero(self):
        pair = recorded()
        pair["baseline"]["publications"] = dict.fromkeys(["date", "totals", "missing"])
        pair["candidate"]["usage"]["calls"].pop()
        result = scoring.compare(pair)
        self.assertIsNone(result["baseline"]["precision"])
        self.assertEqual(result["baseline"]["recall"], 0)
        self.assertEqual(result["candidate"]["usage"]["observed_tokens"], 100)
        self.assertIsNone(result["candidate"]["usage"]["total_tokens"])
        self.assertIsNone(result["relative_overhead"])
        del pair["baseline"]["publications"]["missing"]
        pair["baseline"]["usage"] = {"expected_calls": 0, "calls": []}
        pair["candidate"]["usage"] = recorded()["candidate"]["usage"]
        result = scoring.compare(pair)
        self.assertIsNone(result["baseline"]["recall"])
        self.assertIsNone(result["token_delta"])

    def test_gap_and_32_goals_keep_denominator(self):
        pair = recorded()
        pair["goals"] = [{**pair["goals"][0], "id": str(i), "task_id": str(i)} for i in range(32)]
        pair["selection"] = [goal["id"] for goal in pair["goals"]]
        pair["sources"] = dict.fromkeys(pair["selection"], pair["sources"]["task-1"])
        for arm in ("baseline", "candidate"):
            view = pair[arm]
            view["overview"]["observation_count"] = 32
            row = view["overview"]["observations"][0]
            view["overview"]["observations"] = [{**row, "task_id": k} for k in pair["selection"]]
            view["overview"]["observations"][0].update(result=None, gap="technical")
            view["judgments"] = view["publications"] = dict.fromkeys(pair["selection"])
        arm = scoring.compare(pair)["candidate"]
        self.assertEqual(arm["publications"]["absent"], 32)
        self.assertEqual(arm["evidence"]["gap"], 1)
        pair["goals"].append({**pair["goals"][0], "id": "extra"})
        with self.assertRaises(ValueError):
            scoring.compare(pair)

    def test_rejects_rebinding_duplicates_and_bounds(self):
        for change in (
            lambda p: p["goals"].append(p["goals"][0]),
            lambda p: p["selection"].append("task-1"),
            lambda p: p["candidate"]["overview"]["observations"][0].update(task_id="other"),
            lambda p: p["candidate"]["overview"]["observations"][0].update(readCursor="changed"),
            lambda p: p["candidate"]["usage"]["calls"][1].update(id="worker-1"),
            lambda p: p["candidate"]["usage"]["calls"][1].update(total_tokens=99),
            lambda p: p["candidate"]["usage"]["calls"][1].update(cached_input_tokens=10),
            lambda p: p["candidate"]["overview"].update(padding="x" * 65536),
            lambda p: p["goals"][0].update(text="x" * (1 << 20)),
        ):
            pair = recorded()
            change(pair)
            with self.assertRaises(ValueError):
                scoring.compare(pair)
        cursor = json.loads((FIXTURES / "cursor.json").read_text())
        cursor["candidate"]["reads"]["task-1"]["artifact"]["revision"] = "wrong"
        with self.assertRaises(ValueError):
            scoring.compare(cursor)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pair"
            for payload in [b'{"private":1,"private":1}', b"x" * (scoring.MAX_BYTES + 1)]:
                path.write_bytes(payload)
                proc = subprocess.run([sys.executable, scoring.__file__, path], capture_output=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse(proc.stdout)
                self.assertNotIn(b"private", proc.stderr)

    def test_partial_and_total_only_measures(self):
        partial = scoring.usage(
            {"expected_calls": 2, "calls": [{"id": "first", "input_tokens": 7}]}
        )
        self.assertEqual(partial["observed_tokens"], 7)
        self.assertIsNone(partial["total_tokens"])
        complete = scoring.usage(
            {"expected_calls": 1, "calls": [{"id": "other", "total_tokens": 12}]}
        )
        self.assertEqual(complete["total_tokens"], 12)

    def test_exact_json_byte_limits(self):
        pair = recorded()
        for arm in ("baseline", "candidate"):
            view = pair[arm]["overview"]
            view["padding"] = ""
            view["padding"] = "x" * (scoring.VIEW_BYTES - scoring.size(view))
        self.assertEqual(scoring.compare(pair)["baseline"]["overview_bytes"], scoring.VIEW_BYTES)
        pair["candidate"]["overview"]["padding"] += "x"
        with self.assertRaises(ValueError):
            scoring.compare(pair)


class PaidReuseTest(unittest.TestCase):
    def fixture(self, n=8, prefix="case"):
        calls = []

        def call(name, kind, amount):
            key = prefix + "-" + name
            calls.append(
                dict(
                    kind=kind,
                    limit=100,
                    finish="stop",
                    usage=dict(id=key, input_tokens=amount - 1, output_tokens=1),
                )
            )
            return key

        doc = {"digest": "sha256:" + "1" * 64, "revision": "r1"}
        row = dict(
            id=prefix,
            budget=1000,
            reserve=300,
            sources=[doc, dict(doc, revision="r2")],
            note_source=dict(doc),
            select=call("s", "select", 50),
            create=call("c", "create", 120),
            calls=calls,
            goals=[],
            raw=[],
            note=[],
            rescue=[],
        )
        for i in range(n):
            pair = ["D1/1", f"D2/{i + 2}", "B"]
            row["goals"].append(pair)
            for name, price in [("raw", 90), ("note", 50)]:
                row[name].append(
                    dict(calls=[call(name + str(i), "read", price)], answer=pair.copy(), stop=None)
                )
        row["rescue"] = copy.deepcopy(row["note"])
        return row

    def test_paid_once_and_aggregate_cli(self):
        f = FIXTURES / "reuse.jsonl"
        self.assertEqual(json.loads(f.read_text()), self.fixture())
        result = json.loads(subprocess.check_output([sys.executable, reuse.__file__, f]))
        self.assertEqual(result["first"], {"note": 4, "rescue": 4})
        self.assertEqual(result["physical"]["total_tokens"], 1290)
        final = result["points"][-1]
        self.assertEqual(final["raw"]["below_reserve"], 1)
        self.assertEqual(final["note"]["below_reserve"], 0)
        self.assertEqual(final["note"]["total"], 570)
        self.assertEqual(final["note"]["create"], 120)
        self.assertEqual(final["note"]["solved"], 8)
        self.assertEqual(result["points"][2]["note"]["delta"], 0)
        self.assertFalse(result["points"][2]["note"]["qualifies"])

    def test_paid_restoration_and_no_second_restore(self):
        row = self.fixture()
        for arm in ("rescue", "note"):
            row[arm][0]["answer"] = [None, None, None]
        row["calls"].append(
            dict(
                kind="restore",
                limit=100,
                finish="stop",
                usage=dict(id="again", input_tokens=165, output_tokens=5),
            )
        )
        row["rescue"][0]["calls"].append("again")
        row["rescue"][0]["answer"] = row["goals"][0]
        data = reuse.evaluate([row])
        self.assertEqual(data["points"][4]["note"]["recall"], 0.8)
        self.assertFalse(data["points"][4]["note"]["qualifies"])
        self.assertEqual(data["first"], {"note": 6, "rescue": 8})
        self.assertEqual(data["points"][-1]["note"]["lost"], 1)
        self.assertEqual(data["points"][-1]["rescue"]["total"], 740)
        row["rescue"][1]["calls"].append("again")
        with self.assertRaisesRegex(ValueError, "case 1"):
            reuse.evaluate([row])

    def test_cap_while_room_remains(self):
        row = self.fixture()
        row["calls"] = row["calls"][:1]
        row["calls"][0].update(finish="length", limit=1)
        row.update(create=None, note_source=None)
        for arm in reuse.ARMS:
            row[arm] = [dict(answer=[None] * 3, stop="selection", calls=[]) for _ in range(8)]
        r = reuse.evaluate([row])
        p = r["points"][-1]["note"]
        self.assertEqual((p["truncated"], p["remaining"], p["absent"]), (1, 950, 16))
        self.assertEqual(r["limits"]["select"], {"1": 1})
        self.assertEqual(p["select_truncated"], 1)
        self.assertIsNone(p["precision"])
        self.assertIsNone(r["first"]["note"])
        row["note"][0]["answer"] = row["goals"][0]
        with self.assertRaises(ValueError):
            reuse.evaluate([row])

    def test_partial_missing_usage_and_revision_mismatch(self):
        row = self.fixture()
        del row["calls"][1]["usage"]["output_tokens"]
        result = reuse.evaluate([row])
        self.assertIsNone(result["points"][-1]["note"]["total"])
        self.assertIsNone(result["first"]["note"])
        row["note_source"]["revision"] = "stale"
        with self.assertRaisesRegex(ValueError, "case 1"):
            reuse.evaluate([row])

    def test_budget_duplicate_identity_and_limits(self):
        rows = [self.fixture(prefix=f"s{i}") for i in range(64)]
        self.assertEqual(reuse.evaluate(rows)["cases"], 64)
        with self.assertRaisesRegex(ValueError, "case 65"):
            reuse.evaluate([*rows, self.fixture()])
        for mutate in [
            lambda x: x.update(budget=600),
            lambda x: x["calls"][0].update(limit=0),
            lambda x: x["goals"].append(x["goals"][0]),
            lambda x: x["calls"].append(x["calls"][0]),
            lambda x: x["raw"][1].update(calls=x["raw"][0]["calls"]),
        ]:
            row = self.fixture()
            mutate(row)
            with self.assertRaisesRegex(ValueError, "case 1"):
                reuse.evaluate([row])
        for data in [b" " * reuse.MAX_LINE + b"x", b'{"a":1,"a":2}']:
            with self.assertRaisesRegex(ValueError, "case 1"):
                list(reuse.records(io.BytesIO(data)))

    def test_paid_wrong_answer_and_shared_prefix(self):
        a, b = self.fixture(prefix="a"), self.fixture(prefix="b")
        b["select"] = a["select"]
        b["calls"][0] = copy.deepcopy(a["calls"][0])
        for case in (a, b):
            for mode in ("note", "rescue"):
                case[mode][0]["answer"][0] = "wrong"
                case[mode][1]["answer"][1] = "wrong"
        result = reuse.evaluate([a, b])
        self.assertEqual(result["physical"]["total_tokens"], 2530)
        self.assertEqual(result["points"][-1]["raw"]["total"], 1540)
        self.assertIsNone(result["first"]["note"])
        self.assertEqual(result["points"][-1]["note"]["wrong"], 4)

    def test_strict_precision_and_unserved_last_question(self):
        rows = [self.fixture(n=5, prefix=f"p{i}") for i in range(10)]
        for row in rows[:7]:
            for arm in ("note", "rescue"):
                row[arm][0]["answer"][0] = "wrong"
        point = reuse.evaluate(rows)["points"][-1]["note"]
        self.assertEqual(point["precision"], 0.93)
        self.assertLess(point["delta"], 0)
        self.assertFalse(point["qualifies"])

        row = self.fixture()
        unused = row["raw"][-1]["calls"][0]
        row["calls"] = [c for c in row["calls"] if c["usage"]["id"] != unused]
        row["raw"][-1] = dict(calls=[], answer=[None] * 3, stop="budget")
        scores = reuse.evaluate([row])["points"]
        self.assertTrue(scores[-2]["note"]["qualifies"])
        self.assertLess(scores[-1]["note"]["delta"], 0)
        self.assertEqual(scores[-1]["raw"]["budget_miss"], 1)
        self.assertFalse(scores[-1]["note"]["qualifies"])


class ParagraphReplayTest(unittest.TestCase):
    def setUp(self):
        self.data = (FIXTURES / "paragraphs.jsonl").read_bytes()
        self.row = scoring.decode(self.data)

    def test_select_and_replay(self):
        sample = paragraphs.evaluate(io.BytesIO(self.data))[0]
        self.assertEqual(
            [s["indices"] for s in sample["expand"]["steps"]], [[0], [0, 1], [0, 1, 2]]
        )
        self.assertEqual(sample["expand"]["counts"]["visible"], 3)
        self.assertEqual(sample["fragment"]["counts"]["length"], 2)
        self.assertEqual(sample["fragment"]["counts"]["missing_b"], 2)
        self.assertEqual(sample["fragment"]["recall"], 2 / 6)
        self.assertEqual(
            sample["fragment"]["total_tokens"], 155 + 147 + 2 * (103 + 1536)
        )
        self.assertEqual(sample["expand"]["precision"], 1)
        self.row["questions"][1]["goal"][0] = "different"
        self.row["questions"][1]["anchors"] = [2]
        self.row["questions"][2]["phrase"] = "Другой текст"
        changed = paragraphs.replay(self.row)["expand"]
        self.assertEqual(changed["steps"][1]["indices"], [0, 1])
        self.assertFalse(changed["steps"][1]["visible"])
        self.assertIsNone(changed["steps"][2]["remaining"])
        self.assertIsNone(changed["total_tokens"])
        self.assertIsNone(changed["recall"])

    def test_unknown_stops_spend_and_budget_blocks_do_not_erase_goals(self):
        for key, value in (
            ("calls", []),
            ("model", "different"),
            ("second", "B\nChanged"),
        ):
            result = paragraphs.replay({**self.row, key: value})["raw"]
            self.assertIsNone(result["total_tokens"])
            self.assertEqual(result["observed_tokens"], 155)
            self.assertTrue(all(x["state"] == "unknown" for x in result["steps"]))
        self.row["selection"]["input_tokens"] = 15000
        # The same prompt under a smaller output cap has no receipt.
        self.assertIsNone(paragraphs.replay(self.row)["fragment"]["total_tokens"])
        self.row["selection"]["input_tokens"] = 16300
        blocked = paragraphs.replay(self.row)["raw"]
        self.assertEqual(blocked["counts"]["budget"], 3)
        self.assertEqual(blocked["counts"]["absent"], 6)
        self.assertEqual(blocked["recall"], 0)

    def test_size_bound_and_receipt_integrity(self):
        self.assertEqual(len(paragraphs.evaluate(io.BytesIO(self.data * 64))), 64)
        for data in (self.data * 65, b" " * (paragraphs.MAX_LINE + 1), b""):
            with self.assertRaises(ValueError):
                paragraphs.evaluate(io.BytesIO(data))
        for key, value in (
            ("calls", self.row["calls"] + [self.row["calls"][0]]),
            ("questions", self.row["questions"] * 3),
            ("first", "a\n" + "b" * 32768),
            ("second", "b\n" + "x\n\n" * 32 + "x"),
        ):
            with self.assertRaises(ValueError):
                paragraphs.replay({**self.row, key: value})
        self.row["calls"][0]["usage"]["output_tokens"] = 1537
        with self.assertRaises(ValueError):
            paragraphs.replay(self.row)
