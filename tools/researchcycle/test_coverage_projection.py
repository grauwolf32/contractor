"""Shared projection of the frozen calibration, test and transfer projects."""
import json
import unittest

from panels import EVIDENCE, ROOT, PANELS, grid, outcome, world
from stopping_transfer import confirm

FIXTURE = ROOT / "api/testdata/research-coverage.txt"


def project_lines():
    frozen = json.loads((EVIDENCE / "qualification-coverage-20261214.json").read_bytes())
    for panel in PANELS:
        for cell, flags in grid():
            expected = frozen["panels"][panel][cell + "-split"]["arms"]["complete"]["outcome"]
            for i in range(32):
                rows, groups, tape, truth = world(("coverage-v1", panel, cell, i), flags)
                choice = confirm(list(zip(groups, rows, tape)), 2)
                if outcome(choice, truth) != expected[i]:
                    raise ValueError("the archived decision changed")
                # No ground truth in the fixture. The last field is test-only.
                columns = ["".join(map(str, column)) for column in zip(*rows)]
                yield " ".join((str(3 if panel == "transfer" else 2), "".join(map(str, groups)),
                                *columns, "".join(map(str, tape)), "-" if choice is None else str(choice)))


class Projection(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(list(project_lines()), FIXTURE.read_text().splitlines())


if __name__ == "__main__":
    print("\n".join(project_lines()))
