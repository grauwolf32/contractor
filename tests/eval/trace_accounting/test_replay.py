"""Regression tests for the frozen numerical study, with no external dependencies."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from all_reads import count_reads
from combine_metrics import prefix
from metrics_resume import DATA, Run, gather, load_snapshot
from publish_metrics import reproduce
from synthesis_metrics import assemble


class ReplayTests(unittest.TestCase):
    def test_reference_totals_and_partial_coverage(self):
        output = reproduce()
        profiles = {p["profile"]: p for p in output["profiles"]}
        self.assertEqual(len(output["members"]), 8)
        self.assertEqual(sum(p["tokens"] for p in profiles.values()), 62_109_310)
        self.assertEqual(sum(p["checkpoints"] for p in profiles.values()), 215)
        self.assertEqual(sum(p["checks"] for p in profiles.values()), 130)
        self.assertEqual(sum(p["lastCompactFailures"] for p in profiles.values()), 6)
        self.assertEqual(profiles["selection"]["matched4M"]["tokens"], 7_758_441)
        self.assertEqual(profiles["context"]["matched4M"]["tokens"], 7_119_138)
        self.assertEqual(output["review"]["metered"], 6)
        self.assertEqual(output["review"]["requests"], 7)
        self.assertEqual(output["review"]["known_usd"], "0.0535225538")
        self.assertEqual(output["review"]["combined_estimate_usd"], "14.310368688")
        for member in output["members"]:
            if member["case"] == "vaultpay":
                self.assertIsNone(member["semanticFamiliesAmongUseful"])

    def test_boundary_does_not_skip_an_expensive_run(self):
        row = Run(3, 0, 0, 0, False, "useful", (), "1", "1")
        rows = [row, replace(row, tokens=9), row]
        self.assertEqual(prefix(rows, 3)["checks"], 1)
        self.assertEqual(prefix(rows, 6)["tokens"], 3)
        self.assertEqual(prefix(rows, 12)["checks"], 2)
        self.assertEqual(prefix(rows, 15)["status"], "completed_at_boundary")
        self.assertEqual(prefix(rows, 16)["status"], "ended_before_boundary")

    def test_first_read_after_checkpoint_is_not_a_repeat(self):
        run = Run(100, 40, 2, 0, False, "", (1,), "", "")
        result = count_reads([run, replace(run, offsets=(0, 0, 1, 2))])
        self.assertEqual(result["readsAfterCheckpoint"], 3)
        self.assertEqual(result["repeatReadsAfterCheckpoint"], 2)
        self.assertEqual(result["runsWithRepeatAfterCheckpoint"], 1)

    def test_incomplete_or_inconsistent_ledger(self):
        members = json.loads((DATA / "snapshot.json").read_bytes())["members"]
        text = (DATA / "runs.csv").read_text(encoding="utf-8")
        for invalid in (
            text.rsplit("\n", 2)[0],
            text.replace("T01-R02", "T01-R01", 1),
            text.replace("succeeded,,0,,", "succeeded,,1,,", 1),
            text.replace(",useful,", ",,", 1),
        ):
            with self.assertRaises(ValueError):
                gather(members, invalid)

    def test_changed_label_fails_historical_comparison(self):
        snapshot, ledger = load_snapshot()
        ledger["T01"][1] = replace(ledger["T01"][1], grade="limited")
        with self.assertRaisesRegex(ValueError, "historical comparison"):
            assemble(snapshot, ledger)

    def test_standalone_copy_and_stale_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "tests/eval/trace_accounting"
            docs = Path(tmp) / ".local/docs/research" / DATA.name
            scripts.mkdir(parents=True)
            docs.mkdir(parents=True)
            for path in Path(__file__).parent.glob("*.py"):
                shutil.copyfile(path, scripts / path.name)
            for name in ("snapshot.json", "runs.csv", "results.md"):
                shutil.copyfile(DATA / name, docs / name)

            def check():
                return subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-S",
                        str(scripts / "publish_metrics.py"),
                        "--check",
                    ],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )

            clean = check()
            self.assertEqual(clean.returncode, 0, clean.stderr)
            stale = docs / "results.md"
            original = stale.read_bytes()
            stale.write_bytes(b"old")
            self.assertIn("results.md differs", check().stderr)
            self.assertEqual(stale.read_bytes(), b"old")
            stale.write_bytes(original)
            ledger = docs / "runs.csv"
            ledger.write_bytes(ledger.read_bytes().replace(b"300293", b"300294", 1))
            dirty = check()
            self.assertNotEqual(dirty.returncode, 0)
            self.assertIn("digest mismatch", dirty.stderr)


if __name__ == "__main__":
    unittest.main()
