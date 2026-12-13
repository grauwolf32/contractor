"""Reproduce the closed table example through the actual summary and cursor owners."""

import asyncio
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import research_context as scoring

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "scripts/fixtures/research_context"
sys.path.insert(0, str(ROOT / "runtime/tests"))

from test_hypothesis_result_context import ContextClient, paired_views, reader
from contractor_runtime.toolsets.common.versions import ModelArtifacts
from contractor_runtime.toolsets.run_artifacts.tools import ReadArtifactTool
from fakes.worker_state import WorkerState
from contractor_runtime import shared_config
from contractor_runtime.contracts import SharedConfig, decode_private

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
