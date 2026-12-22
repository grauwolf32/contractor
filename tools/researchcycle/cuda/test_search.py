"""Policy, evidence and persistence regressions using generated numerical fixtures."""

import copy
import io
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from panels import (
    BASE,
    CHECK_BYTES,
    FLOW,
    SIMPLE,
    canonical,
    digest,
    read_json,
    save_json,
    simulate,
)
from prepare import encode
from sampling import DEVELOP, TRANSFER, project
from selection import (
    add_counts,
    budget,
    check_policy,
    choose,
    grid,
    independent,
    order_key,
    passed,
    passing_thresholds,
    quality,
    worst,
)
from study import (
    HERE,
    freeze,
    make_plan,
    measure,
    read_grid,
    recount,
    selection,
    transfer,
    unpack_counts,
    validate,
)


def split(mode, name):
    return SimpleNamespace(
        source=mode,
        models=b"fixture",
        key=name,
        projects=[{"seed": name, "family": name, "sha256": name, "table": name}],
    )


class Ranking(unittest.TestCase):
    def test_native_pass_table_and_close_precision_keys(self):
        thresholds = passing_thresholds()
        self.assertEqual(len(thresholds), 129)
        for w, minimum in enumerate(thresholds):
            for t in range(97):
                self.assertEqual(t >= minimum, passed(t, w, 1))

        # Equal recall. A difference of one in the cross-product must beat
        # the simpler control. Equal ratios with different counts stay tied.
        worlds = 4 * 4096

        def rows(t, w):
            return [[t, w, 128 * worlds - t - w, 0]] + [
                [1_300_000, 0, 128 * worlds - 1_300_000, 0]
            ] * 7

        almost = [rows(1_499_999, 1), rows(1_500_000, 1)]
        equal = [rows(1_350_000, 27_000), rows(1_450_000, 29_000)]
        self.assertEqual(choose([BASE, FLOW], almost, worlds), ([1, 0], 2))
        self.assertEqual(choose([BASE, FLOW], equal, worlds), ([0, 1], 2))

    def test_strict_bounds(self):
        self.assertFalse(passed(384, 1, 5))
        self.assertFalse(passed(93, 7, 1))
        self.assertTrue(passed(94, 7, 1))
        self.assertIsNone(quality([0, 0, 128, 0], 1)[1])
        self.assertEqual(order_key(BASE, [[0, 0, 128, 0]] * 8, 1)[0], 0)
        with self.assertRaises(ValueError):
            quality([80, 4, 43, 1], 1)

    def test_worst_environment_and_cost(self):
        high = [[90, 2, 36, 1]] * 8
        weak = high.copy()
        weak[5] = [76, 0, 52, 0]
        self.assertEqual(choose([BASE, FLOW], [weak, high], 1), ([1, 0], 1))
        weak[5], weak[6] = weak[6], weak[5]
        self.assertEqual(choose([BASE, FLOW], [weak, high], 1), ([0, 1], 2))
        short = (4, *BASE[1:])
        self.assertEqual(choose([BASE, short], [high, high], 1), ([1, 0], 2))
        self.assertEqual(budget(BASE), 648568)
        self.assertEqual(budget(short), 414208)

    def test_exact_minima_with_empty_publications_and_invalid_stress(self):
        strong = [95, 4, 29, 1]
        low_recall = [78, 0, 50, 1]
        low_precision = [80, 9, 39, 0]
        rows = [strong, low_precision, low_recall] + [strong] * 5
        self.assertEqual(
            worst(rows, 1), (quality(low_recall, 1)[0], quality(low_precision, 1)[1])
        )
        for i in range(6):
            empty = rows.copy()
            empty[i] = [0, 0, 128, 0]
            self.assertEqual(worst(empty, 1), (0, None))
        rows[-1] = [95, 4, 29, 2]
        with self.assertRaises(ValueError):
            worst(rows, 1)

    def test_world_grouping(self):
        rows = [[0, 0, 0, 0] for _ in range(8)]
        add_counts(rows, [(90, 2, 36)] * 8 + [(77, 7, 44)] * 24)
        self.assertEqual(rows[7], [321, 23, 168, 1])
        with self.assertRaises(ValueError):
            add_counts(rows, [(100, 1, 27)] * 32)
        with self.assertRaises(ValueError):
            add_counts(rows, [(True, 1, 126)] * 32)

    def test_grid(self):
        spec = read_grid(HERE / "wide.json")
        policies = grid(spec)
        self.assertEqual(len(policies), 4860)
        self.assertEqual(len({p[:4] for p in policies}), 135)
        self.assertIn(SIMPLE, policies)
        self.assertIn(FLOW, policies)
        policies.clear()
        self.assertEqual(len(grid(spec)), 4860)
        with self.assertRaises(ValueError):
            grid({**spec, "joint": [False, 1]})
        for key, values in [
            ("margin", [-2]),
            ("depth", [11]),
            ("cut", [True]),
            ("cut", [1, 1]),
            ("route", [5]),
            ("cut", list(range(1, 100))),
        ]:
            with self.assertRaises(ValueError):
                grid({**spec, key: values})
        with self.assertRaises(ValueError):
            check_policy((0, 2, 1, 1, 1, 1, 10))

    def test_overlap_before_search(self):
        dev = split("develop", "a")
        for field in ("seed", "family", "table", "sha256"):
            other = split("transfer", "b")
            other.projects[0][field] = "a"
            with self.assertRaises(ValueError):
                independent(dev, other)

    def test_failed_selection_is_not_a_winner(self):
        dev, other = split("develop", "a"), split("transfer", "b")
        plan = make_plan(dev, other, read_grid(HERE / "small.json"), {})
        scores = [[[0, 0, 512, 0]] * 8 for _ in range(plan["policy_count"])]
        frozen = selection(plan, scores, 4)
        self.assertEqual(frozen["status"], "exploratory")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for name, obj in (
                ("plan", plan),
                ("scores", scores),
                ("selection", frozen),
            ):
                save_json(out / (name + ".json"), obj)
            self.assertEqual(validate(out, dev, other, {})[1], frozen)
            with self.assertRaises(FileExistsError):
                save_json(out / "selection.json", frozen)
            with self.assertRaises(ValueError):
                validate(out, dev, other, {"backend": "other"})
            changed = copy.deepcopy(frozen)
            changed["candidate"]["cut"] += 1
            (out / "selection.json").unlink()
            save_json(out / "selection.json", changed)
            with self.assertRaises(ValueError):
                validate(out, dev, other, {})

    def test_incomplete_or_duplicate_json(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.json"
            p.write_text('{"cut":[1],"cut":[2]}')
            with self.assertRaises(ValueError):
                read_grid(p)
            with self.assertRaises(ValueError):
                read_json(p)

    def test_packed_count_bounds(self):
        raw = bytes([96, 32] * 32)
        self.assertEqual(unpack_counts(io.BytesIO(raw), 1, 1)[0][0], [384, 128, 0, 0])
        for bad in (raw[:-1], raw + raw, bytes([97, 0] * 32), bytes([85, 44] * 32)):
            with self.assertRaises(ValueError):
                unpack_counts(io.BytesIO(bad), 1, 1)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.binary = Path(temp.name) / "cycles-cpu"
        subprocess.run(["make", "cpu", f"OUT={temp.name}"], cwd=HERE, check=True)
        cls.data = encode("example", 81, *project(DEVELOP[0], 81))
        # Fixed zero logits make the exact risks 0.75 and 0.5 respectively.
        cls.weights = b"".join(
            struct.pack(f"<{3 * n + 1}d", *([0.0] * n + [1.0] * n + [0.0] * (n + 1)))
            for n in (121, 121, 160)
        )

    def evaluate(self, policies, data=None, trace=0, expect=0):
        header = struct.pack("<ii", len(policies), trace) + self.weights
        request = header + b"".join(struct.pack("<7i", *p) for p in policies)
        result = subprocess.run(
            [self.binary],
            input=request + (self.data if data is None else data),
            capture_output=True,
            check=False,
            timeout=20,
        )
        self.assertEqual(result.returncode, expect, result.stderr)
        return result.stdout

    def test_generation_and_held_out_families(self):
        for i, family in enumerate(DEVELOP + TRANSFER):
            seed = 80000 + i * 10000 + 11
            values = project(family, seed)
            self.assertEqual(
                digest(encode(family, seed, *values)),
                digest(encode(family, seed, *project(family, seed))),
            )
            self.assertEqual((values[2] < 32).sum(), 96)
            self.assertTrue(np.all(values[0].max(axis=1) < values[-1]))

    def test_invalid_native_batch(self):
        bad = bytearray(self.data)
        struct.pack_into("<i", bad, 8, 730)
        self.assertFalse(self.evaluate([BASE], bad, expect=1))
        self.assertFalse(self.evaluate([BASE], self.data[:-1], expect=1))
        self.assertFalse(self.evaluate([(11, *BASE[1:])], expect=1))
        self.assertFalse(self.evaluate([BASE], bytes(128), trace=2, expect=1))
        self.assertFalse(
            self.evaluate([BASE], bytes([98]) * 129 + self.data, trace=2, expect=1)
        )

    def test_precomputed_likelihoods_and_native_count_bounds(self):
        subprocess.run(
            ["make", "test-native", f"OUT={self.binary.parent}"], cwd=HERE, check=True
        )

    def test_native_development_totals_and_compact_stream(self):
        cases = [self.data, encode("alternate", 92, *project(TRANSFER[1], 92))]
        policies = grid(read_grid(HERE / "small.json"))
        panel = SimpleNamespace(
            models=self.weights, projects=cases, load=cases.__getitem__
        )
        expected, _, _ = measure(self.binary, panel, policies, 0)
        for pause in (0, 1):
            compact = io.BytesIO()
            totals, projects, _ = measure(
                self.binary, panel, policies, pause, compact=compact
            )
            self.assertEqual(projects, [])
            self.assertEqual(totals, expected)
            compact.seek(0)
            self.assertEqual(
                unpack_counts(compact, len(policies), len(cases)), expected
            )
        with self.assertRaisesRegex(ValueError, "development request"):
            simulate(
                self.binary,
                panel,
                policies,
                None,
                replay=True,
                min_right=passing_thresholds(),
            )

    def test_frozen_search_and_offline_recount(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "results"

            def fixture(mode, family, seed):
                panel = split(mode, family)
                data = encode(family, seed, *project(family, seed))
                panel.projects[0].update(seed=seed, sha256=digest(data))
                panel.models = self.weights
                panel.load = lambda i: [data][i]
                panel.path = Path(temp) / mode
                panel.path.mkdir()
                doc = {"projects": panel.projects, "source": mode}
                panel.key = digest(canonical(doc))
                save_json(panel.path / "manifest.json", doc)
                return panel

            dev = fixture("develop", DEVELOP[0], 91)
            hold = fixture("transfer", TRANSFER[0], 92)
            spec = {k: [v[0]] for k, v in read_grid(HERE / "small.json").items()}
            tool = {"backend": "cpu"}
            plan = make_plan(dev, hold, spec, tool)
            freeze(self.binary, dev, hold, plan, out, 0)
            self.assertFalse((out / "transfer.json").exists())
            transfer(self.binary, dev, hold, tool, out, 0)
            self.assertFalse(recount(out)["passed"])
            with self.assertRaisesRegex(ValueError, "already recorded"):
                transfer(self.binary, dev, hold, tool, out, 0)
            path = out / "transfer.json"
            doc = read_json(path)
            doc["projects"][0]["counts"][0][0] = [1, 0, 127]
            path.write_bytes(canonical(doc))
            with self.assertRaisesRegex(ValueError, "transfer drift"):
                recount(out)

    def test_observations_and_trace(self):
        raw = self.evaluate([BASE, FLOW, SIMPLE], trace=1)[3 * 384 :]
        self.assertEqual(len(raw), CHECK_BYTES)
        a = np.ndarray((4096, 278), dtype="<i2", buffer=raw, strides=(600, 2))
        points = a[:, 104:203].reshape(-1, 11, 9)
        self.assertTrue((points[:, 0, 0] >= 0).all())
        known = a[:, 2:96:3].reshape(4, 8, 128, 32)
        self.assertFalse(known[:, 6].any())
        self.assertTrue(known[:, 7].any())
        self.assertTrue((a[:, 203] != a[:, 239]).any())
        self.assertTrue((a[:, 203] != a[:, 221]).any())
        for j in (203, 221, 239):
            self.assertTrue((a[:, j] != a[:, j + 9]).all())
        self.assertTrue((a[:, 266:] == -1).all())

    def test_policy_changes_and_threshold_reuse(self):
        rows = [
            (0, 2, 0, 0, 0, 1, 49),
            (0, 2, 0, 0, 0, 1, 50),
            (0, -1, 0, 0, 0, 1, 50),
            (4, 2, 0, 0, 0, 1, 50),
            (4, 2, 2, 0, 1, 0, 75),
            (4, 2, 3, 1, 1, 0, 75),
            (10, 16, 4, 1, 1, 1, 50),
        ]
        out = self.evaluate(rows)
        stats = np.frombuffer(out, dtype="<i4").reshape(len(rows), 32, 3)
        self.assertTrue((stats.sum(-1) == 128).all())
        self.assertTrue((stats[0, :, 2] == 128).all())
        self.assertTrue((stats[1, :, 0] > 0).all())
        self.assertEqual(len({s.tobytes() for s in stats}), len(rows))
        self.assertEqual(self.evaluate([rows[1]]), stats[1].tobytes())

    def test_all_paths_and_irregular_batches(self):
        # Nine paths are active at once. Exercise repeated paths after a
        # group boundary, uneven cut counts and a final different prefix.
        rows = [
            (4, 2, route, replan, 1, 1, 50)
            for route in range(5)
            for replan in range(2)
            if (route, replan) != (1, 1)
        ]
        rows.insert(1, (*rows[0][:-1], 49))
        rows += [rows[0], rows[3], (8, -1, 4, 1, 0, 1, 50)]
        single = {row: self.evaluate([row]) for row in set(rows)}
        self.assertEqual(self.evaluate(rows), b"".join(single[row] for row in rows))

    def test_pipeline_preserves_order_and_closes_on_consumer_error(self):
        data = [
            self.data,
            encode("alternate", 92, *project(TRANSFER[1], 92)),
            self.data,
        ]
        policy = [(0, 2, 0, 1, 1, 1, 50)]
        expected = [self.evaluate(policy, item) for item in data]
        self.assertNotEqual(expected[0], expected[1])
        calls, observed = [], []

        def load(i):
            calls.append(("request", i))
            return data[i]

        def consume(i, raw, trace):
            calls.append(("result", i))
            self.assertEqual(i, len(observed))
            self.assertFalse(trace)
            observed.append(raw)

        panel = SimpleNamespace(models=self.weights, projects=data, load=load)
        for pause in (0, 1):
            calls.clear()
            observed.clear()
            simulate(self.binary, panel, policy, consume, pause_ms=pause)
            self.assertEqual(observed, expected)
            self.assertEqual(calls[1], ("result", 0) if pause else ("request", 1))

        def stop(*_):
            raise RuntimeError("cancelled")

        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            simulate(self.binary, panel, policy, stop)


if __name__ == "__main__":
    unittest.main()
