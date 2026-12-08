"""Unit tests for pure helper functions in entities/extract.py."""

import os
import tempfile
import unittest
from collections import Counter

from entities.extract import compile_alias_matcher, resolve_entity, save_discovered_candidates


class TestExtract(unittest.TestCase):
    
    def setUp(self):
        self.alias_map = {
            "पीएम मोदी": 1,
            "भारत": 2,
            "रिजर्व बैंक": 3
        }

    def test_resolve_entity_exact_match(self):
        """Test exact matches resolve correctly."""
        self.assertEqual(resolve_entity("पीएम मोदी", self.alias_map), 1)
        self.assertEqual(resolve_entity("भारत", self.alias_map), 2)
        
    def test_resolve_entity_case_insensitive(self):
        """Test exact matches are case-insensitive."""
        self.alias_map["nifty 50"] = 4
        self.assertEqual(resolve_entity("NIFTY 50", self.alias_map), 4)

    def test_resolve_entity_substring_alias_in_word(self):
        """Test when the alias is a substring of the extracted word."""
        # alias="पीएम मोदी", word="माननीय पीएम मोदी जी"
        self.assertEqual(resolve_entity("माननीय पीएम मोदी जी", self.alias_map), 1)
        
    def test_resolve_entity_substring_word_in_alias(self):
        """Test when the extracted word is a substring of the alias."""
        # alias="रिजर्व बैंक", word="रिजर्व"
        self.assertEqual(resolve_entity("रिजर्व", self.alias_map), 3)

    def test_resolve_entity_no_match(self):
        """Test when there is no overlap."""
        self.assertIsNone(resolve_entity("अज्ञात", self.alias_map))

    def test_resolve_entity_short_alias_no_false_positive(self):
        """Short aliases should not false-match inside unrelated words."""
        self.alias_map["आप"] = 10
        self.alias_map["सपा"] = 11
        self.alias_map["us"] = 12
        self.alias_map["it"] = 13

        self.assertIsNone(resolve_entity("आपके", self.alias_map))
        self.assertIsNone(resolve_entity("सप्ताह", self.alias_map))
        self.assertIsNone(resolve_entity("focus", self.alias_map))
        self.assertIsNone(resolve_entity("hospital", self.alias_map))
        # Boundary-separated short aliases still match
        self.assertEqual(resolve_entity("US economy", self.alias_map), 12)
        self.assertEqual(resolve_entity("आप", self.alias_map), 10)

    def test_resolve_entity_with_compiled_matcher(self):
        """Pre-compiled matcher should preserve boundary safety and speed."""
        self.alias_map["us"] = 12
        matcher = compile_alias_matcher(self.alias_map)
        self.assertEqual(resolve_entity("US economy", self.alias_map, compiled_matcher=matcher), 12)
        self.assertIsNone(resolve_entity("focus", self.alias_map, compiled_matcher=matcher))

    def test_save_discovered_candidates(self):
        counts = Counter({"अडानी पोर्ट्स": 4, "ए": 10, "कम": 1, "सेबी": 2})
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "candidates.json")
            saved = save_discovered_candidates(counts, path=out_path, min_count=2)
            mentions = [c["mention"] for c in saved]
            self.assertIn("अडानी पोर्ट्स", mentions)
            self.assertIn("सेबी", mentions)
            self.assertNotIn("ए", mentions)
            self.assertNotIn("कम", mentions)


if __name__ == "__main__":
    unittest.main()
