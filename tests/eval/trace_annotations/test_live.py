import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import live


class AdmissionTests(unittest.TestCase):
    def test_missing_or_partial_usage_drains_eight_and_retains_all_twenty_four(self):
        for value, completeness in [(17, "partial"), (None, "unavailable")]:
            with self.subTest(completeness=completeness), tempfile.TemporaryDirectory() as tmp:
                now = [1000]
                members = [{"memberId": str(n), "experimentId": "e"} for n in range(24)]
                submitted = []

                class Client:
                    def pages(
                        self, path, *, members=members, value=value, completeness=completeness
                    ):
                        return [
                            {
                                "member": {"memberId": m["memberId"]},
                                "execution": {"state": "succeeded"},
                                "usage": {
                                    "totalTokens": {
                                        "value": value if m["memberId"] == "0" else 17,
                                        "completeness": completeness
                                        if m["memberId"] == "0"
                                        else "complete",
                                    }
                                },
                            }
                            for m in members
                        ]

                def submit(client, member, submitted=submitted):
                    submitted.append(member["memberId"])
                    return {"state": "submitted"}

                def pause(seconds, now=now):
                    now[0] += seconds

                with (
                    patch.object(live, "verify", return_value=members),
                    patch.object(live, "check_current"),
                    patch.object(live.h, "submit_member", side_effect=submit),
                    patch.object(live, "collect", return_value={"diagnostic": True}),
                    redirect_stdout(io.StringIO()),
                ):
                    live.run(
                        Client(),
                        {
                            "expected": 24,
                            "concurrency": 8,
                            "experiment": {"id": "e"},
                            "budgets": {
                                "memberMs": 4500000,
                                "wallMs": 14400000,
                                "reservation": 3032768,
                                "maxKnownTokens": 30000000,
                            },
                        },
                        Path(tmp),
                        clock=lambda now=now: now[0],
                        pause=pause,
                    )
                final = json.loads((Path(tmp) / "dispatch-final.json").read_text())
                self.assertEqual(len(submitted), 8)
                self.assertEqual(final["peakActive"], 8)
                self.assertEqual(len(final["settled"]), 8)
                self.assertEqual(len(final["unsubmitted"]), 16)
                self.assertEqual(final["expected"], 24)
                self.assertEqual(final["stopReason"], "usage_incomplete")
                self.assertEqual(final["settled"]["0"]["completeness"], completeness)
