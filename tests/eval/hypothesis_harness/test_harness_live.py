import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import harness_live as live
import harness_recipe as r


class BoundedAdmissionTests(unittest.TestCase):
    def test_partial_or_unknown_usage_stops_new_members_and_drains_eight(self):
        for value, completeness in [(17, "partial"), (None, "unavailable")]:
            with (
                self.subTest(completeness=completeness),
                tempfile.TemporaryDirectory() as root,
            ):
                members = [
                    {
                        "memberId": str(i),
                        "experimentId": "e",
                        "caseId": "team-notes",
                        "variantId": "control",
                    }
                    for i in range(16)
                ]
                submitted = []
                clock_value = [1000]
                pin = {
                    "name": "stride",
                    "source": {
                        "namespace": "skills",
                        "name": "stride",
                        "revision": "r1",
                    },
                    "sourceDigest": "sha256:" + "1" * 64,
                    "sourceSize": 123,
                }
                manifest = {
                    "experiment": {"id": "e"},
                    "traceDirectory": "unused",
                    "skills": {"stride": {"snapshot": pin}},
                    "budgets": {
                        "memberMs": 4500000,
                        "wallMs": 14400000,
                        "maxObservedTotalTokens": 30000000,
                        "memberTokenReservation": 3032768,
                    },
                }

                class Client:
                    def pages(
                        self,
                        path,
                        *,
                        members=members,
                        value=value,
                        completeness=completeness,
                    ):
                        return [
                            {
                                "member": {"memberId": m["memberId"]},
                                "execution": {
                                    "ref": {"kind": "audit", "id": "a" + m["memberId"]},
                                    "state": "succeeded",
                                },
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

                def pause(seconds, clock_value=clock_value):
                    clock_value[0] += seconds

                def collect(*args, pin=pin):
                    return {
                        "structural": True,
                        "skillPins": [pin],
                        "proposals": [],
                        "evidence": [],
                    }

                with (
                    patch.object(live, "verify_remote", return_value=members),
                    patch.object(live, "verify_current_selections"),
                    patch.object(live.h, "submit_member", side_effect=submit),
                    patch.object(
                        live.materials_live, "collect_audit", side_effect=collect
                    ),
                    patch.object(
                        live.materials_live,
                        "publish_result",
                        return_value={
                            "receipt": {"recordSha256": "sha256:" + "2" * 64}
                        },
                    ),
                    redirect_stdout(io.StringIO()),
                ):
                    live.run(
                        Client(),
                        manifest,
                        Path(root),
                        clock=lambda clock_value=clock_value: clock_value[0],
                        pause=pause,
                    )
                final = json.loads((Path(root) / "dispatch-final.json").read_text())
                self.assertEqual(len(submitted), 8)
                self.assertEqual(final["peakActive"], 8)
                self.assertEqual(len(final["settled"]), 8)
                self.assertEqual(final["stopReason"], "usage_incomplete")
                self.assertEqual(len(final["unsubmitted"]), 8)
                self.assertEqual(final["expected"], r.EXPECTED)
                self.assertEqual(final["settled"]["0"]["completeness"], completeness)
                record = json.loads((Path(root) / "members/0.json").read_text())
                self.assertEqual(
                    record["nativeRow"]["usage"]["totalTokens"]["value"], value
                )


if __name__ == "__main__":
    unittest.main()
