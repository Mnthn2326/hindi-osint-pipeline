"""Unit tests for Hindi/English sentence-level evidence extraction."""

import unittest

from impact.classify import compute_continuous_sentiment
from impact.evidence import extract_evidence_sentence, split_sentences


class TestEvidence(unittest.TestCase):
    def test_split_sentences_hindi_and_english(self):
        text = "आज बाजार में तेजी रही। आरबीआई ने रेपो रेट स्थिर रखा! What next?"
        sents = split_sentences(text)
        self.assertEqual(len(sents), 3)
        self.assertEqual(sents[1], "आरबीआई ने रेपो रेट स्थिर रखा!")

    def test_extract_evidence_sentence_matches_alias(self):
        text = "आज शेयर बाजार खुला। आरबीआई ने बैंकों के लिए नया नियम जारी किया। निवेशकों में उत्साह है।"
        ev = extract_evidence_sentence(text, ["Reserve Bank of India", "आरबीआई"])
        self.assertEqual(ev, "आरबीआई ने बैंकों के लिए नया नियम जारी किया।")

    def test_extract_evidence_sentence_fallback_lead(self):
        text = "पहला वाक्य सामान्य है। दूसरा वाक्य भी सामान्य है।"
        ev = extract_evidence_sentence(text, ["अज्ञात"])
        self.assertEqual(ev, "पहला वाक्य सामान्य है।")

    def test_extract_evidence_empty(self):
        self.assertEqual(extract_evidence_sentence("", ["RBI"]), "")

    def test_compute_continuous_sentiment(self):
        score = compute_continuous_sentiment(
            ["सकारात्मक", "तटस्थ", "नकारात्मक"], [0.82, 0.12, 0.06]
        )
        self.assertAlmostEqual(score, 0.76, places=4)
        neg_score = compute_continuous_sentiment(
            ["नकारात्मक", "तटस्थ", "सकारात्मक"], [0.90, 0.05, 0.05]
        )
        self.assertAlmostEqual(neg_score, -0.85, places=4)


if __name__ == "__main__":
    unittest.main()
