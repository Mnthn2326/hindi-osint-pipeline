"""Unit tests for pure helper functions in entities/extract.py."""

import os
import tempfile
import unittest
from collections import Counter

from entities.extract import (
    compile_alias_matcher,
    extract_dict_entities_from_text,
    extract_entities_from_texts,
    resolve_entity,
    save_discovered_candidates,
)
from reproducibility import build_hf_load_kwargs, get_inference_config, set_global_seed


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

    def test_ambiguous_substring_collision_and_case_guards(self):
        """Ambiguous shared stems must not hijack unrelated entities; lowercase acronyms rejected."""
        ambig_map = {
            "भारत": 1,
            "भारतीय रेलवे": 2,
            "भारतीय स्टेट बैंक": 3,
            "us": 4,
            "it": 5,
            "आप": 6,
            "सोना": 7,
        }
        matcher = compile_alias_matcher(ambig_map)
        # 'भारतीय' appears in both entity 2 and 3 -> ambiguous -> must return None
        self.assertIsNone(resolve_entity("भारतीय", ambig_map, compiled_matcher=matcher))
        # Lowercase 'us' / 'it' without ORG/LOC tag must be rejected
        self.assertEqual(extract_dict_entities_from_text("it is hard for us", ambig_map, matcher), set())
        self.assertEqual(extract_dict_entities_from_text("US IT sector rallied", ambig_map, matcher), {4, 5})
        # Ambiguous Hindi words require domain cues in dict scan
        self.assertEqual(extract_dict_entities_from_text("आप कैसे हैं और जल्दी सोना चाहिए", ambig_map, matcher), set())
        self.assertEqual(extract_dict_entities_from_text("आप पार्टी ने दिल्ली चुनाव की बैठक की", ambig_map, matcher), {6})
        self.assertEqual(extract_dict_entities_from_text("सोना की कीमत में उछाल", ambig_map, matcher), {7})

    def test_ner_only_dict_only_and_hybrid_modes(self):
        alias_map = {
            "आरबीआई": 1,
            "रेपो दर": 2,
            "बैंकिंग सेक्टर": 3,
            "आप": 4,
        }
        text = "आरबीआई ने रेपो दर स्थिर रखी और बैंकिंग सेक्टर को राहत मिली। आप कैसे हैं?"

        def _mock_ner(inputs):
            return [[{"word": "आरबीआई", "entity_group": "ORG"}, {"word": "नई संस्था", "entity_group": "ORG"}] for _ in inputs]

        ner_ids, ner_unmatched, _ = extract_entities_from_texts([text], alias_map, mode="ner_only", ner_pipeline=_mock_ner)
        dict_ids, dict_unmatched, _ = extract_entities_from_texts([text], alias_map, mode="dict_only")
        hyb_ids, hyb_unmatched, _ = extract_entities_from_texts([text], alias_map, mode="hybrid", ner_pipeline=_mock_ner)

        self.assertEqual(ner_ids, {1})
        self.assertEqual(dict_ids, {1, 2, 3})  # 'आप' filtered out as non-political pronoun
        self.assertEqual(hyb_ids, {1, 2, 3})
        self.assertEqual(ner_unmatched["नई संस्था"], 1)
        self.assertEqual(hyb_unmatched["नई संस्था"], 1)
        self.assertEqual(len(dict_unmatched), 0)

    def test_reproducibility_helpers(self):
        self.assertEqual(set_global_seed(42), 42)
        cfg = get_inference_config("ner", "NER_MODEL_NAME", "ai4bharat/IndicNER", "NER_MODEL_REVISION", seed=7)
        self.assertEqual(cfg.seed, 7)
        self.assertIsInstance(build_hf_load_kwargs(cfg), dict)


if __name__ == "__main__":
    unittest.main()
