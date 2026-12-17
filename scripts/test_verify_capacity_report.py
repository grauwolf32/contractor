import copy
import unittest

from verify_capacity_report import AXES, CLEANUP, COUNTS, LOADS, WORKLOADS, reject_duplicates, validate


def manifest():
    rows = []
    for workload in sorted(WORKLOADS):
        for offered in sorted(LOADS):
            for seed in range(3):
                counts = dict.fromkeys(COUNTS, 0) | {"successful": offered}
                distribution = {"n": offered, "p50": 5, "p95": 7, "p99": 9}
                rows.append(dict(workload=workload, offered=offered, seed=seed, variant="baseline",
                                 attempted=offered, counts=counts, queue_ms=dict(distribution),
                                 duration_ms=dict(distribution), settings=dict.fromkeys(AXES, "base"),
                                 cleanup=dict.fromkeys(CLEANUP, 0),
                                 source_counts=dict(download=1, extract=1, parse=1)))
    for axis in sorted(AXES):
        for base in rows[:3]:
            control = copy.deepcopy(base)
            control["variant"] = axis
            control["settings"][axis] = "changed"
            rows.append(control)
    return dict(schema="contractor.capacity.baseline.v1", environment="synthetic-disposable",
                revision="a" * 40, waves=rows,
                frozen=dict(machine="fixture-machine", fixture_digest="fixture",
                            pgx_pool=8, deadline=60000, resource_stops=["disk"], drain=5000))


class ReportTest(unittest.TestCase):
    def test_valid(self):
        validate(manifest())

    def test_missing_and_duplicate(self):
        report = manifest()
        report["waves"].pop(0)
        with self.assertRaisesRegex(ValueError, "missing repeats"):
            validate(report)
        report = manifest()
        report["waves"].append(copy.deepcopy(report["waves"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate wave"):
            validate(report)

    def test_denominator_and_reconciled_stop(self):
        report = manifest()
        row = report["waves"][3]
        row["counts"]["successful"] -= 1
        with self.assertRaisesRegex(ValueError, "unreconciled"):
            validate(report)
        row["counts"]["queued"] = 1
        with self.assertRaisesRegex(ValueError, "did not drain"):
            validate(report)
        row["stop"] = "disk"
        row["duration_ms"]["n"] -= 1
        validate(report)

    def test_control_cannot_change_multiple_axes(self):
        report = manifest()
        axis = report["waves"][-1]["variant"]
        other = sorted(AXES - {axis})[0]
        for row in report["waves"]:
            if row["variant"] == axis:
                row["settings"][other] = "changed"
        with self.assertRaisesRegex(ValueError, "named axis"):
            validate(report)

    def test_cleanup_and_measurement_sample_count(self):
        report = manifest()
        report["waves"][0]["cleanup"]["allocations"] = 1
        with self.assertRaisesRegex(ValueError, "cleanup|leaked"):
            validate(report)
        report = manifest()
        report["waves"][0]["queue_ms"]["n"] += 1
        with self.assertRaisesRegex(ValueError, "sample denominator"):
            validate(report)

    def test_duplicate_json_keys(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            reject_duplicates([("attempted", 10), ("attempted", 50)])
