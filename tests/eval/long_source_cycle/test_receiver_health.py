import datetime
import unittest

from receiver_health import campaign_budget, lease_observation, require_capacity


class ReceiverHealthTests(unittest.TestCase):
    def test_saturated_shared_inventory_and_budget_drift_block_admission(self):
        budget = campaign_budget(
            formal_members=8, runs_per_member=60, qualification_runs=14, reserve_runs=50
        )
        healthy = {
            "healthy": True,
            "gapRecorded": False,
            "inventoryId": "owned",
            "runs": 14,
            "remainingRunSlots": budget["runBudget"] - 14,
            "spoolBytes": 100,
            "remainingBytes": budget["byteBudget"] - 100,
            "files": 14,
            "remainingFileSlots": budget["fileBudget"] - 14,
            "diskFreeBytes": 1 << 40,
            **{
                key: budget[key]
                for key in (
                    "runBudget",
                    "byteBudget",
                    "fileBudget",
                    "perRunByteLimit",
                    "perRunSpanLimit",
                )
            },
        }
        require_capacity(
            healthy, inventory="owned", budget=budget, remaining_planned_runs=480
        )
        for changed in (
            {"runBudget": 256, "runs": 256, "remainingRunSlots": 0},
            {"gapRecorded": True, "healthy": False},
            {"inventoryId": "other-study"},
            {"diskFreeBytes": 0},
            {"runs": 100, "remainingRunSlots": budget["runBudget"] - 100},
        ):
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                require_capacity(
                    healthy | changed,
                    inventory="owned",
                    budget=budget,
                    remaining_planned_runs=480,
                )

    def test_missing_optional_lease_fields_are_unknown_not_fabricated_proof(self):
        observation = lease_observation(
            {"instanceId": "test", "state": "idle", "busySlots": 0},
            datetime.datetime.now(datetime.UTC),
        )
        self.assertFalse(observation["leaseEvidenceAvailable"])
        self.assertIsNone(observation["heartbeatAgeSeconds"])
        self.assertIsNone(observation["leaseRemainingSeconds"])


if __name__ == "__main__":
    unittest.main()
