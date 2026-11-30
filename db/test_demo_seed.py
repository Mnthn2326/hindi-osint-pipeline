"""Unit tests for the deterministic demo dataset builder."""

import unittest

from db.demo_seed import build_demo_dataset


class TestDemoSeed(unittest.TestCase):
    def test_demo_dataset_structure_and_outlier(self):
        dataset = build_demo_dataset()
        self.assertGreaterEqual(len(dataset), 5)

        outlets = set()
        for ev in dataset:
            self.assertIn("representative_text", ev)
            self.assertGreaterEqual(len(ev["articles"]), 3)
            ent_names = {e["canonical_name"] for e in ev["entities"]}
            for art in ev["articles"]:
                outlets.add(art["source_id"].split("/")[2])
                self.assertEqual(set(art["impacts"].keys()), ent_names)

        self.assertIn("viral-spin.example.com", outlets)


if __name__ == "__main__":
    unittest.main()
