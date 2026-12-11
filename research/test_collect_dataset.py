"""Unit tests for the reproducible research dataset collection framework."""

import unittest

from research.collect_dataset import (
    build_event_grouped_splits,
    classify_language_bucket,
    compute_dataset_statistics,
    merge_raw_records,
    process_collected_corpus,
    render_statistics_markdown,
    resolve_redistribution_mode,
)


def _make_raw(
    idx: int,
    url: str,
    outlet: str,
    title: str,
    text: str,
    pub_at: str = "2026-11-20T09:00:00",
    is_synthetic: bool = False,
):
    return {
        "record_id": f"hash_{idx}",
        "url": url,
        "outlet": outlet,
        "source_connector": "news_rss",
        "source_type": "news",
        "title": title,
        "raw_text": text,
        "published_at": pub_at,
        "collected_at": "2026-12-10T18:00:00+00:00",
        "content_hash": f"hash_{idx}",
        "redistribution_mode": "reference_and_snippet",
        "is_synthetic": is_synthetic,
        "metadata": {},
    }


class TestResearchDatasetCollection(unittest.TestCase):
    def test_synthetic_records_rejected_and_copyright_mode_resolved(self):
        registry = {
            "default_redistribution_mode": "reference_and_snippet",
            "sources": {
                "pib.gov.in": {"redistribution_mode": "public_domain_reference_and_summary"},
                "bbc.com": {"redistribution_mode": "reference_and_snippet"},
            },
        }
        self.assertEqual(resolve_redistribution_mode("pib.gov.in", registry), "public_domain_reference_and_summary")
        self.assertEqual(resolve_redistribution_mode("bbc.com", registry), "reference_and_snippet")
        self.assertEqual(resolve_redistribution_mode("amarujala.com", registry), "reference_and_snippet")

        raw = [
            _make_raw(1, "https://www.bbc.com/hindi/1", "bbc.com", "T1", "आरबीआई ने रेपो रेट स्थिर रखा।"),
            _make_raw(2, "https://clickbait.example.com/1", "clickbait.example.com", "T2", "नकली खबर"),
            _make_raw(3, "https://www.ndtv.com/1", "ndtv.com", "T3", "कृत्रिम खबर", is_synthetic=True),
        ]
        merged, rejected = merge_raw_records([], raw)
        self.assertEqual(len(merged), 1)
        self.assertEqual(rejected, 2)
        self.assertEqual(merged[0]["outlet"], "bbc.com")

    def test_language_buckets(self):
        self.assertEqual(classify_language_bucket("आरबीआई ने आज मौद्रिक नीति समीक्षा की घोषणा की।"), "hi_devanagari")
        self.assertEqual(
            classify_language_bucket("Breaking update: आज Nifty 50 में heavy rally देखने को मिली।"),
            "hi_en_codemixed",
        )
        self.assertEqual(classify_language_bucket("Reserve Bank kept the policy rate unchanged today."), "en_only")

    def test_dedup_syndication_candidate_events_and_leak_free_splits(self):
        wire = (
            "नई दिल्ली (भाषा): भारतीय रिजर्व बैंक की मौद्रिक नीति समिति ने रेपो रेट को 6.50% पर स्थिर रखा। "
            "गवर्नर ने कहा कि महंगाई नियंत्रण प्राथमिकता है।"
        )
        raw = [
            _make_raw(1, "https://www.bbc.com/hindi/rbi-1", "bbc.com", "आरबीआई फैसला", wire, "2026-11-20T09:00:00"),
            # Same-outlet near-duplicate -> skipped
            _make_raw(2, "https://m.bbc.co.uk/hindi/rbi-1-upd", "bbc.com", "आरबीआई फैसला अपडेट", wire + " यह भी पढ़ें: ईएमआई।", "2026-11-20T10:00:00"),
            # Cross-outlet syndicated -> kept and clustered together
            _make_raw(3, "https://www.amarujala.com/rbi-1", "amarujala.com", "रेपो रेट स्थिर", wire.replace("(भाषा):", ""), "2026-11-20T11:00:00"),
            # Different event (Nifty rally) at same time
            _make_raw(4, "https://www.news18.com/nifty-1", "news18.com", "निफ्टी उछाल", "निफ्टी 50 और सेंसेक्स आज 450 अंक उछलकर बंद हुए। विदेशी निवेशकों ने बैंकिंग शेयर खरीदे।", "2026-11-21T10:00:00"),
            # Recurring RBI headline 30 days later -> must NOT merge with event 1
            _make_raw(5, "https://www.aajtak.in/rbi-dec", "aajtak.in", "दिसंबर आरबीआई फैसला", wire, "2026-12-20T09:00:00"),
            # English-only post -> skipped_non_hindi
            _make_raw(6, "https://www.bbc.com/news/en-1", "bbc.com", "EN", "Stock markets closed higher in London trading today.", "2026-11-22T09:00:00"),
        ]

        processed, events, stats = process_collected_corpus(raw)
        by_id = {r["record_id"]: r for r in processed}
        self.assertEqual(by_id["hash_2"]["status"], "skipped_same_outlet_near_duplicate")
        self.assertEqual(by_id["hash_6"]["status"], "skipped_non_hindi")
        self.assertEqual(by_id["hash_1"]["status"], "kept")
        self.assertEqual(by_id["hash_3"]["status"], "kept")
        # hash_1 and hash_3 share a syndication cluster and candidate_event_id
        self.assertEqual(by_id["hash_1"]["syndication_cluster_id"], by_id["hash_3"]["syndication_cluster_id"])
        self.assertEqual(by_id["hash_1"]["candidate_event_id"], by_id["hash_3"]["candidate_event_id"])
        # hash_5 (30 days later) gets a distinct candidate_event_id
        self.assertNotEqual(by_id["hash_1"]["candidate_event_id"], by_id["hash_5"]["candidate_event_id"])

        kept = [r for r in processed if r["status"] == "kept"]
        splits = build_event_grouped_splits(kept, events)
        split_eids = {
            k: {r["candidate_event_id"] for r in rows} for k, rows in splits.items()
        }
        self.assertEqual(split_eids["train"] & split_eids["dev"], set())
        self.assertEqual(split_eids["train"] & split_eids["test"], set())
        self.assertEqual(split_eids["dev"] & split_eids["test"], set())

        # Incomplete quality gates honestly flagged for small test corpus
        self.assertEqual(stats["quality_gates"]["overall_status"], "INCOMPLETE")
        md = render_statistics_markdown(stats)
        self.assertIn("INCOMPLETE", md)

    def test_quality_gates_complete_only_when_all_targets_met(self):
        kept = []
        events = []
        for eid in range(1, 61):  # 60 multi-article events
            events.append(
                {
                    "candidate_event_id": eid,
                    "article_count": 10,
                    "unique_outlets": 3,
                }
            )
            for j in range(10):  # 600 articles total (within 500-1000)
                kept.append(
                    {
                        "record_id": f"r_{eid}_{j}",
                        "url": f"https://www.bbc.com/hindi/{eid}_{j}",
                        "outlet": "bbc.com",
                        "source_connector": "news_rss",
                        "language_bucket": "hi_devanagari",
                        "status": "kept",
                        "published_at": "2026-11-20T09:00:00",
                        "collected_at": "2026-12-10T18:00:00+00:00",
                        "redistribution_mode": "reference_and_snippet",
                        "syndication_cluster_id": eid * 10 + j,
                        "syndication_cluster_size": 1,
                        "candidate_event_id": eid,
                    }
                )
        stats = compute_dataset_statistics(kept, kept, events)
        self.assertEqual(stats["quality_gates"]["overall_status"], "COMPLETE")


if __name__ == "__main__":
    unittest.main()
