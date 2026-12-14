import unittest

from finite_choice import ROOTS, UNIT, Channel, Solver, price, see
from precision_frontier import frontier, slack


class FiniteChoiceTest(unittest.TestCase):
    def test_histories_partition_the_same_mass(self):
        for copied in (True, False):
            ch = Channel(45, 18, 30, copied)
            self.assertEqual(sum(sum(ch.weights(root)) for root in ROOTS), UNIT)
            for root in ROOTS:
                for q in "RNQXZ":
                    likelihood = [ch.weights(see(root, q, y)) for y in (0, 1)]
                    both = tuple(sum(v) for v in zip(*likelihood, strict=True))
                    self.assertEqual(ch.weights(root), both)

    def test_memory_and_copy_condition_on_original(self):
        r = see(ROOTS[2], "R", 0)
        ch = Channel(45, 18, 30, True)
        self.assertEqual(ch.weights(r), ch.weights(see(r, "N", 0)))
        self.assertEqual(sum(ch.weights(see(r, "N", 1))), 0)
        independent = Channel(45, 18, 30)
        self.assertGreater(sum(independent.weights(see(r, "N", 1))), 0)
        with self.assertRaises(ValueError):
            see(r, "R", 0)

    def test_zero_memory_error_and_reserved_measurement(self):
        s = Solver(Channel(15, 2, 0), 1, 4)
        for root in ROOTS:
            self.assertEqual(s.mass(root), s.mass(see(root, "R", root[0])))
            self.assertNotIn("X", s.options(root, 1))
            self.assertNotIn("Z", s.options(root, 4, locked=True))
            self.assertEqual(price(root, "X"), 2)
            self.assertEqual(price(see(root, "X", 1), "Z"), 1)
            with self.assertRaises(ValueError):
                s.after(root, 1, "X")

    def test_all_four_actions_can_matter(self):
        for expected, p, e, m, b, state in (
            ("O", 45, 2, 1, 2, "10"),
            ("Q", 15, 2, 30, 4, "10"),
            ("N", 45, 18, 30, 4, "10"),
            ("R", 15, 2, 30, 2, "01"),
        ):
            s = Solver(Channel(p, e, m), 1, 4)
            states, aggregate, _ = s.compare(b)
            best = s.key(states[state][2]["exact"])[0]
            self.assertEqual(
                [q for q in "RNQO" if s.key(states[state][2][q])[0] == best], [expected]
            )
            self.assertGreaterEqual(
                s.key(aggregate["exact"])[0], s.key(aggregate["fixed"])[0]
            )

    def test_feasible_and_no_strictly_feasible_policy(self):
        high = [Channel(15, 18, 30)]
        bound, strict, _ = frontier(high, 2)
        self.assertEqual(bound.hit, 0)
        self.assertIsNone(strict)
        low = [Channel(45, 2, 1)]
        bound, strict, proof = frontier(low, 4)
        self.assertGreater(slack(strict), 0)
        self.assertGreaterEqual(bound.hit, strict.hit)
        self.assertLessEqual(bound.spent, 4 * UNIT)
        self.assertGreater(len(proof), 0)
