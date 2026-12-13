import unittest

import harness_recipe as r


class TransferTests(unittest.TestCase):
    def test_six_fresh_cases_have_exact_public_inventory_and_strata(self):
        self.assertEqual(r.EXPECTED, 24)
        self.assertEqual(len(r.CASES), 6)
        self.assertEqual(r.verify_documents()["projects"], 3)
        for name in r.CASES:
            raw = r.bundle(name)
            self.assertEqual(raw, r.bundle(name))
            self.assertLessEqual(len(raw), 65536)
            self.assertEqual(b"def dispatch" in raw, name.endswith("-source"))
            self.assertNotIn(b"expectedDisposition", raw)
        self.assertEqual(len(r.source_pins()), 9)

    def test_existing_item_rubric_and_model_variants_are_reused(self):
        self.assertEqual(r.VARIANTS, {"control": "1", "candidate": "2"})
        self.assertIs(r.review_summary, r.prior.review_summary)
        self.assertEqual(r.OBJECTIVE, r.prior.OBJECTIVE)
        self.assertTrue(r.implementation_digest().startswith("sha256:"))


if __name__ == "__main__":
    unittest.main()
