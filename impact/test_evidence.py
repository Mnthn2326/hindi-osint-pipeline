"""Unit tests for Hindi/English sentence-level evidence extraction."""

import unittest

from impact.classify import compute_continuous_sentiment
from impact.evidence import extract_entity_context, extract_evidence_sentence, split_sentences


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

    def test_extract_entity_context_modes_and_multi_entity_separation(self):
        article = (
            "अंतरराष्ट्रीय बाजार में कच्चा तेल 92 डॉलर पर पहुंचा। "
            "तेल उत्पादक कंपनी ओएनजीसी के मुनाफे में जोरदार बढ़ोतरी हुई। "
            "निवेशकों ने ऊर्जा शेयर खरीदे। "
            "जेट ईंधन महंगा होने से विमानन क्षेत्र की लागत बढ़ी और मुनाफे पर दबाव है। "
            "आईटी सेक्टर पर इसका कोई असर नहीं पड़ा।"
        )
        ctx_full = extract_entity_context(article, ["विमानन", "Aviation Sector"], mode="full")
        ctx_target = extract_entity_context(article, ["विमानन", "Aviation Sector"], mode="target_sentence")
        ctx_win = extract_entity_context(article, ["विमानन", "Aviation Sector"], mode="window", window_before=1, window_after=1)

        self.assertIn("ओएनजीसी", ctx_full.context_text)
        self.assertNotIn("ओएनजीसी", ctx_target.context_text)
        self.assertIn("विमानन", ctx_target.context_text)
        self.assertEqual(ctx_target.evidence_sentence, ctx_win.evidence_sentence)
        self.assertNotIn("ओएनजीसी", ctx_win.context_text)
        self.assertIn("विमानन", ctx_win.context_text)

    def test_window_preserves_trailing_negation_and_preceding_attribution(self):
        article = (
            "वित्त मंत्रालय के वरिष्ठ अधिकारियों ने बताया: "
            "समीक्षा बैठक में पेटीएम के अनुपालन की जांच की गई। "
            "कंपनी ने सभी सेवाएं सामान्य रहने का दावा किया। "
            "हालांकि केंद्रीय बैंक ने नए ग्राहकों पर रोक बरकरार रखी।"
        )
        # Mention of पेटीएम is at index 1; index 0 is attribution lead, index 3 is trailing contrast ('हालांकि')
        ctx = extract_entity_context(article, ["पेटीएम", "Paytm"], mode="window", window_before=1, window_after=1)
        self.assertIn("अधिकारियों ने बताया", ctx.context_text)
        self.assertIn("हालांकि केंद्रीय बैंक", ctx.context_text)

    def test_short_alias_boundary_safety(self):
        article = "आपके शहर में मौसम सामान्य है। आज आप पार्टी ने नई घोषणा की।"
        ev = extract_evidence_sentence(article, ["आप"])
        self.assertEqual(ev, "आज आप पार्टी ने नई घोषणा की।")


if __name__ == "__main__":
    unittest.main()
