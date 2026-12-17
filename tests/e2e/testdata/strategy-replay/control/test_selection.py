import unittest
from decimal import Decimal

from strategy.selection import choose


class Selector(unittest.TestCase):
    def test_rank_tie_and_last_price(self):
        same = (Decimal(10),) * 21
        prices = dict.fromkeys("DCBA", same)
        self.assertEqual(choose(prices, 3), ["A", "B", "C"])
        prices["D"] = same[:-1] + (Decimal(12),)
        prices["A"] = same[:-1] + (Decimal(9),)
        self.assertEqual(choose(prices, 2), ["D", "B"])
