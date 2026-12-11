"""Unit tests for near-duplicate & syndication detection and controlled evaluation."""

import unittest

from preprocessing.dedup import (
    cluster_syndicated_articles,
    compute_minhash,
    compute_pair_similarity,
    compute_simhash,
    embedding_cosine_similarity,
    is_near_duplicate,
    minhash_similarity,
    normalize_for_dedup,
    simhash_similarity,
    tfidf_cosine_similarity,
)
from research.experiments.evaluate_dedup import run_evaluation


class TestDedup(unittest.TestCase):
    def test_normalize_strips_wire_tags_and_boilerplate(self):
        raw = (
            "नई दिल्ली, 10 दिसंबर (भाषा): आरबीआई ने रेपो रेट को 6.50% पर स्थिर रखा। "
            "यह भी पढ़ें: बाजार में हलचल।"
        )
        norm = normalize_for_dedup(raw)
        self.assertNotIn("भाषा", norm)
        self.assertNotIn("यह भी पढ़ें", norm)
        self.assertIn("आरबीआई", norm)

    def test_exact_duplicate_and_syndicated_article_detected(self):
        base = (
            "आरबीआई ने रेपो रेट को 6.50 प्रतिशत पर स्थिर रखा\n\n"
            "नई दिल्ली (भाषा): भारतीय रिजर्व बैंक की मौद्रिक नीति समिति ने लगातार दसवीं बार "
            "रेपो रेट में कोई बदलाव नहीं करने का फैसला किया। बैंकिंग प्रणाली में तरलता संतुलित है।"
        )
        syndicated = (
            "ब्याज दरों पर आरबीआई का बड़ा फैसला, रेपो रेट में बदलाव नहीं\n\n"
            "नई दिल्ली: भारतीय रिजर्व बैंक की मौद्रिक नीति समिति ने लगातार दसवीं बार "
            "रेपो रेट में कोई बदलाव नहीं करने का निर्णय लिया। बैंकिंग प्रणाली में तरलता संतुलित है। "
            "यह भी पढ़ें: होम लोन की ईएमआई पर असर।"
        )
        self.assertTrue(is_near_duplicate(base, base, method="hybrid"))
        self.assertTrue(is_near_duplicate(base, syndicated, method="hybrid"))
        self.assertTrue(is_near_duplicate(base, syndicated, method="minhash"))
        self.assertTrue(is_near_duplicate(base, syndicated, method="simhash"))
        self.assertTrue(is_near_duplicate(base, syndicated, method="tfidf_cosine"))

    def test_independent_same_event_not_merged(self):
        art_a = (
            "आरबीआई ने रेपो दर 6.50% पर यथावत रखी, कर्जदारों को ईएमआई में राहत नहीं\n\n"
            "रिजर्व बैंक की छह सदस्यीय मौद्रिक नीति समिति ने बहुमत से ब्याज दरों को स्थिर रखने का फैसला किया। "
            "होम लोन लेने वाले ग्राहकों को सस्ती ब्याज दरों के लिए अगली तिमाही तक इंतजार करना होगा।"
        )
        art_b = (
            "मौद्रिक नीति में ब्याज दर स्थिर रहने से बैंकिंग शेयरों में मिलाजुला कारोबार\n\n"
            "आज घोषित मौद्रिक समीक्षा के बाद बैंक निफ्टी में सीमित दायरे में उतार-चढ़ाव देखा गया। "
            "अर्थशास्त्रियों ने जीडीपी ग्रोथ के मजबूत अनुमान का स्वागत किया और बॉन्ड यील्ड में गिरावट दर्ज हुई।"
        )
        self.assertFalse(is_near_duplicate(art_a, art_b, method="hybrid"))
        self.assertFalse(is_near_duplicate(art_a, art_b, method="minhash"))

    def test_similar_headline_different_content_not_merged(self):
        art_a = (
            "आरबीआई की बैठक: बड़ा फैसला, जानें आम आदमी पर क्या होगा असर\n\n"
            "आरबीआई ने डिजिटल ऋण देने वाले अनधिकृत मोबाइल ऐप पर लगाम लगाने के लिए सख्त दिशानिर्देश जारी किए हैं। "
            "अब सभी एनबीएफसी को डिजिटल लोन से जुड़े शुल्क पहले से स्पष्ट करने होंगे।"
        )
        art_b = (
            "आरबीआई की बैठक: बड़ा फैसला, जानें आम आदमी पर क्या होगा असर\n\n"
            "केंद्रीय बैंक ने 2000 रुपये के पुराने नोटों को बदलने की प्रक्रिया और क्षेत्रीय कार्यालयों में जमा "
            "सुविधाओं की समय-सीमा पर समीक्षा रिपोर्ट जारी की है।"
        )
        score_guarded = compute_pair_similarity(art_a, art_b, method="hybrid", body_guard=True)
        score_unguarded = compute_pair_similarity(art_a, art_b, method="hybrid", body_guard=False)
        self.assertLess(score_guarded, score_unguarded)
        self.assertFalse(is_near_duplicate(art_a, art_b, method="hybrid", body_guard=True))

    def test_fingerprints_and_cosine_helpers(self):
        t1 = "भारत और अमेरिका के बीच रक्षा समझौता हुआ।"
        t2 = "भारत और अमेरिका के बीच रक्षा समझौता हुआ।"
        self.assertAlmostEqual(minhash_similarity(compute_minhash(t1), compute_minhash(t2)), 1.0, places=4)
        self.assertAlmostEqual(simhash_similarity(compute_simhash(t1), compute_simhash(t2)), 1.0, places=4)
        self.assertAlmostEqual(tfidf_cosine_similarity(t1, t2), 1.0, places=4)
        self.assertAlmostEqual(embedding_cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, places=4)
        self.assertAlmostEqual(embedding_cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=4)

    def test_cluster_syndicated_articles_groups_copies_only(self):
        syn1 = (
            "खुदरा महंगाई घटकर 4.85 प्रतिशत हुई\n\n"
            "नई दिल्ली (भाषा): सब्जियों और दालों की कीमतों में नरमी से नवंबर में खुदरा महंगाई दर "
            "घटकर 4.85 प्रतिशत पर आ गई है। सांख्यिकी मंत्रालय ने यह आंकड़े जारी किए।"
        )
        syn2 = (
            "नवंबर में खुदरा मुद्रास्फीति फिसलकर 4.85 फीसदी पर\n\n"
            "नई दिल्ली (पीटीआई): सब्जियों और दालों के दाम नरम पड़ने से नवंबर में खुदरा महंगाई दर "
            "घटकर 4.85 प्रतिशत पर आ गई है। सांख्यिकी मंत्रालय ने यह आंकड़े जारी किए।"
        )
        indep = (
            "कच्चा तेल महंगा होने से रुपये पर दबाव बढ़ा\n\n"
            "अंतरराष्ट्रीय बाजार में ब्रेंट क्रूड के दाम बढ़ने से डॉलर के मुकाबले रुपया कमजोर हुआ और "
            "आयातकों की डॉलर मांग बढ़ गई।"
        )
        clusters = cluster_syndicated_articles([syn1, indep, syn2], method="hybrid")
        self.assertEqual(sorted(sorted(c) for c in clusters), [[0, 2], [1]])

    def test_controlled_dedup_benchmark_reproducibility(self):
        report = run_evaluation()
        self.assertEqual(report["num_pairs"], 26)
        hybrid_guard = report["methods"]["hybrid_body_guard"]
        self.assertGreaterEqual(hybrid_guard["best"]["f1"], 0.90)
        # Confirm 0.92 threshold misses syndicated/paraphrase pairs
        self.assertLess(hybrid_guard["at_0_92"]["recall"], 0.50)


if __name__ == "__main__":
    unittest.main()
