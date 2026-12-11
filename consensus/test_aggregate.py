"""Unit tests for consensus aggregation logic."""

import itertools
import math
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from consensus.aggregate import (
    DEFAULT_TRUST,
    EMA_ALPHA,
    aggregate_event_consensus,
    aggregate_events_chronologically,
    classify_source_status,
    collapse_outlet_claims,
    compute_alignment,
    compute_branch_deviation,
    compute_consensus,
    compute_disagreement,
    compute_narrative_drift,
    compute_sacred_consensus,
    compute_situation_criticality,
    compute_syndication_factors,
    is_outlier_branch,
    process_batch,
    signed_impact,
    update_source_trust,
)
from db.models import EventEntityConsensus, EventEntityImpact, ImpactLabel, SourceProfile


class TestConsensus(unittest.TestCase):
    
    def test_all_agree(self):
        """Test that full agreement yields 0.0 disagreement."""
        labels = ["positive", "positive", "positive"]
        confs = [0.9, 0.8, 0.95]
        
        self.assertEqual(compute_consensus(labels, confs), "positive")
        self.assertAlmostEqual(compute_disagreement(labels), 0.0, places=4)
        
    def test_fifty_fifty_split(self):
        """Test a 50/50 split and tie-breaking by confidence."""
        labels = ["positive", "positive", "negative", "negative"]
        # average pos conf = (0.9 + 0.7) / 2 = 0.8
        # average neg conf = (0.6 + 0.6) / 2 = 0.6
        # Tie break should pick positive
        confs = [0.9, 0.7, 0.6, 0.6]
        
        self.assertEqual(compute_consensus(labels, confs), "positive")
        
        score = compute_disagreement(labels)
        # 50/50 split with 3 max classes: H = 1.0, max_H = 1.58496
        # normalized = 1.0 / 1.58496 = 0.6309
        expected = 1.0 / math.log2(3)
        self.assertAlmostEqual(score, expected, places=4)
        
    def test_three_way_split(self):
        """Test a perfect 3-way split yields max disagreement (1.0)."""
        labels = ["positive", "negative", "neutral"]
        confs = [0.5, 0.5, 0.9]
        
        # Tie break should pick neutral (0.9 avg conf)
        self.assertEqual(compute_consensus(labels, confs), "neutral")
        
        score = compute_disagreement(labels)
        # H = 1.58496, max_H = 1.58496 -> normalized = 1.0
        self.assertAlmostEqual(score, 1.0, places=4)
        
    def test_empty_and_single(self):
        self.assertEqual(compute_disagreement([]), 0.0)
        self.assertEqual(compute_disagreement(["positive"]), 0.0)

    def test_sacred_consensus_excludes_blocked_source(self):
        """A blocked source (weight=0.0) must not flip the Sacred Timeline."""
        labels = ["positive", "positive", "negative"]
        confs = [0.85, 0.90, 0.99]
        weights = [0.8, 0.8, 0.0]  # 3rd source is blocked

        lbl, sacred_score, disagreement = compute_sacred_consensus(labels, confs, weights=weights)
        self.assertEqual(lbl, "positive")
        self.assertGreater(sacred_score, 0.8)
        self.assertEqual(disagreement, 0.0)

    def test_sacred_consensus_mixed_threshold(self):
        """High disagreement across 3 classes triggers 'mixed' consensus label."""
        labels = ["positive", "negative", "neutral"]
        confs = [0.9, 0.9, 0.8]
        lbl, _, disagreement = compute_sacred_consensus(labels, confs)
        self.assertEqual(lbl, "mixed")
        self.assertAlmostEqual(disagreement, 1.0, places=4)

    def test_branch_deviation_and_outlier(self):
        dev = compute_branch_deviation(signed_impact("negative", 0.9), 0.8)
        self.assertAlmostEqual(dev, 1.7, places=4)
        self.assertTrue(is_outlier_branch(dev, num_outlets=3))
        self.assertFalse(is_outlier_branch(dev, num_outlets=1))

    def test_source_trust_ema_progression(self):
        """Aligned sources rise to authenticated; persistent outliers drop to blocked."""
        good_trust = 0.50
        bad_trust = 0.50
        for _ in range(10):
            good_trust = update_source_trust(good_trust, deviation=0.1)
            bad_trust = update_source_trust(bad_trust, deviation=1.8)

        self.assertEqual(classify_source_status(good_trust), "authenticated")
        self.assertEqual(classify_source_status(bad_trust), "blocked")

    def test_narrative_drift_and_criticality(self):
        self.assertAlmostEqual(compute_narrative_drift([0.2, -0.5]), -0.7, places=4)
        self.assertEqual(compute_narrative_drift([0.2]), 0.0)

        esc_score, esc_status = compute_situation_criticality(
            neg_severity=0.9, drift_velocity=-0.7, spillover_ratio=0.8, disagreement=0.7
        )
        self.assertEqual(esc_status, "ESCALATING")
        self.assertGreaterEqual(esc_score, 0.65)

        imp_score, imp_status = compute_situation_criticality(
            neg_severity=0.1, drift_velocity=0.4, spillover_ratio=0.0, disagreement=0.1
        )
        self.assertEqual(imp_status, "IMPROVING")
        self.assertLess(imp_score, 0.65)


class TestEventLevelTrustUpdate(unittest.TestCase):
    def test_single_outlet_multiple_entities_one_event_single_update(self):
        """One outlet reporting on N entities in one event must receive only ONE EMA update."""
        # Corroborated by a second outlet on both entities, but outlet_a has
        # alignment=1.0 on entity 1 and alignment=0.5 on entity 2 (via peer).
        # Let's construct an event where outlet_a aligns cleanly on 3 entities
        # alongside outlet_b and outlet_c.
        entity_claims = {
            1: [("bbc.com", "positive", 0.90), ("news18.com", "positive", 0.90), ("spin.example", "negative", 0.90)],
            2: [("bbc.com", "neutral", 0.80), ("news18.com", "neutral", 0.80), ("spin.example", "negative", 0.90)],
            3: [("bbc.com", "positive", 0.85), ("news18.com", "positive", 0.85), ("spin.example", "negative", 0.90)],
        }
        trust_state = {}
        results = aggregate_event_consensus(event_id=10, entity_claims=entity_claims, trust_state=trust_state)
        self.assertEqual(len(results), 3)

        # Compute exact expected event-level alignment for spin.example (one EMA step, not 3)
        # All 3 outlets start at DEFAULT_TRUST = 0.50, so weights = [0.5, 0.5, 0.5]
        # On entity 1: sacred = (0.9 + 0.9 - 0.9)/3 = 0.3 -> spin dev = |-0.9 - 0.3| = 1.2 -> align = 0.0
        # On entity 2: sacred = (0 + 0 - 0.9)/3 = -0.3 -> spin dev = |-0.9 - (-0.3)| = 0.6 -> align = 0.4
        # On entity 3: sacred = (0.85 + 0.85 - 0.9)/3 = 0.8/3 -> spin dev = |-0.9 - 0.8/3| = 1.1667 -> align = 0.0
        expected_spin_align = (0.0 + 0.4 + 0.0) / 3.0
        expected_spin_trust = (1.0 - EMA_ALPHA) * DEFAULT_TRUST + EMA_ALPHA * expected_spin_align
        self.assertAlmostEqual(trust_state["spin.example"]["trust"], expected_spin_trust, places=6)
        self.assertEqual(trust_state["spin.example"]["claims"], 3)
        # spin.example should NOT be blocked after a single event (0.445 > 0.40)
        self.assertEqual(classify_source_status(trust_state["spin.example"]["trust"]), "watchlist")

    def test_frozen_weights_within_event_prevent_mid_event_blocking(self):
        """An outlet crossing below block threshold on entity 1 must keep its pre-event weight for entity 2."""
        # Start outlet_x just above block threshold (0.42); it deviates on entity 1 so post-event
        # trust drops < 0.40, yet entity 2 in the SAME event must still use 0.42 (frozen snapshot).
        trust_state = {
            "outlet_x": {"trust": 0.42, "claims": 4, "drifts": 2},
            "outlet_a": {"trust": 0.80, "claims": 4, "drifts": 0},
            "outlet_b": {"trust": 0.80, "claims": 4, "drifts": 0},
        }
        entity_claims = {
            1: [("outlet_a", "positive", 0.90), ("outlet_b", "positive", 0.90), ("outlet_x", "negative", 0.95)],
            2: [("outlet_a", "positive", 0.90), ("outlet_b", "positive", 0.90), ("outlet_x", "negative", 0.95)],
        }
        results = aggregate_event_consensus(event_id=1, entity_claims=entity_claims, trust_state=trust_state)

        # Both entities must have identical sacred_score because frozen_weights were used
        self.assertAlmostEqual(results[0].sacred_score, results[1].sacred_score, places=8)
        expected_sacred = (0.80 * 0.90 + 0.80 * 0.90 - 0.42 * 0.95) / (0.80 + 0.80 + 0.42)
        self.assertAlmostEqual(results[0].sacred_score, expected_sacred, places=6)
        # After event completes, outlet_x drops below 0.40 -> blocked for subsequent events
        self.assertEqual(classify_source_status(trust_state["outlet_x"]["trust"]), "blocked")

    def test_entity_order_invariance(self):
        """Changing entity processing order or entity IDs must yield identical final trust state."""
        base_entities = [
            [("bbc.com", "positive", 0.90), ("amarujala.com", "neutral", 0.60), ("spin.example", "negative", 0.95)],
            [("bbc.com", "negative", 0.85), ("amarujala.com", "negative", 0.80), ("spin.example", "positive", 0.90)],
            [("bbc.com", "neutral", 0.88), ("amarujala.com", "positive", 0.72), ("spin.example", "positive", 0.85)],
            [("bbc.com", "positive", 0.92), ("amarujala.com", "positive", 0.78)],
        ]

        reference_trust = None
        for perm in itertools.permutations(range(len(base_entities))):
            # Remap entity_ids according to permutation and also vary dict insertion order
            events_claims = {
                1: {new_eid: base_entities[orig_idx] for new_eid, orig_idx in enumerate(perm, start=1)},
                2: {new_eid: base_entities[orig_idx] for new_eid, orig_idx in enumerate(reversed(perm), start=1)},
            }
            _, state = aggregate_events_chronologically(
                events_claims,
                event_timestamps={1: datetime(2026, 11, 1), 2: datetime(2026, 11, 2)},
            )
            if reference_trust is None:
                reference_trust = state
            else:
                self.assertEqual(set(state.keys()), set(reference_trust.keys()))
                for outlet in reference_trust:
                    self.assertAlmostEqual(
                        state[outlet]["trust"], reference_trust[outlet]["trust"], places=12
                    )
                    self.assertEqual(state[outlet]["claims"], reference_trust[outlet]["claims"])
                    self.assertEqual(state[outlet]["drifts"], reference_trust[outlet]["drifts"])

    def test_chronological_event_processing_order(self):
        """Events must be processed chronologically by timestamp even when event_ids are out of order."""
        # Event 99 happens BEFORE Event 12 chronologically.
        # In Event 99 (earlier), spin.example deviates strongly and drops trust.
        # In Event 12 (later), spin.example has lower weight than at start.
        events_claims = {
            12: {
                1: [("bbc.com", "positive", 0.90), ("news18.com", "positive", 0.90), ("spin.example", "negative", 0.95)],
            },
            99: {
                1: [("bbc.com", "neutral", 0.90), ("news18.com", "neutral", 0.90), ("spin.example", "negative", 0.95)],
            },
        }
        timestamps = {
            99: datetime(2026, 11, 1, 10, 0),
            12: datetime(2026, 11, 5, 10, 0),
        }

        results, state = aggregate_events_chronologically(events_claims, event_timestamps=timestamps)
        # First result returned must be Event 99 (earlier), second Event 12 (later)
        self.assertEqual([r.event_id for r in results], [99, 12])

        # Verify against explicit chronological replay
        expected_state = {}
        aggregate_event_consensus(99, events_claims[99], expected_state)
        aggregate_event_consensus(12, events_claims[12], expected_state)
        for outlet in expected_state:
            self.assertAlmostEqual(state[outlet]["trust"], expected_state[outlet]["trust"], places=12)

    def test_cold_start_sources_initialization_and_uncorroborated_claims(self):
        """Cold-start outlets initialize at DEFAULT_TRUST and do not change on single-outlet events."""
        events_claims = {
            1: {
                1: [("new_solo.in", "positive", 0.95)],
                2: [("new_solo.in", "negative", 0.90)],
            },
            2: {
                1: [("new_solo.in", "positive", 0.85), ("bbc.com", "positive", 0.88)],
                2: [("new_solo.in", "positive", 0.80), ("bbc.com", "positive", 0.84)],
            },
        }
        timestamps = {1: datetime(2026, 11, 1), 2: datetime(2026, 11, 2)}

        # Step 1: after uncorroborated event 1, new_solo.in stays at DEFAULT_TRUST
        state = {}
        aggregate_event_consensus(1, events_claims[1], state)
        self.assertEqual(state["new_solo.in"]["trust"], DEFAULT_TRUST)
        self.assertEqual(state["new_solo.in"]["claims"], 2)
        self.assertEqual(state["new_solo.in"]["drifts"], 0)
        self.assertEqual(classify_source_status(state["new_solo.in"]["trust"]), "watchlist")

        # Step 2: after corroborated multi-entity event 2, both cold-start outlets update once
        aggregate_event_consensus(2, events_claims[2], state)
        self.assertGreater(state["new_solo.in"]["trust"], DEFAULT_TRUST)
        self.assertGreater(state["bbc.com"]["trust"], DEFAULT_TRUST)
        self.assertEqual(state["new_solo.in"]["claims"], 4)
        self.assertEqual(state["bbc.com"]["claims"], 2)

        # Full chronological run matches incremental event-by-event execution
        _, full_state = aggregate_events_chronologically(events_claims, event_timestamps=timestamps)
        self.assertAlmostEqual(full_state["new_solo.in"]["trust"], state["new_solo.in"]["trust"], places=12)
        self.assertAlmostEqual(full_state["bbc.com"]["trust"], state["bbc.com"]["trust"], places=12)

    def test_multiple_outlets_same_event_and_duplicate_outlet_per_entity(self):
        """Multiple outlets on same event and duplicate outlet URLs within one entity remain bounded & fair."""
        # bbc.com has 2 articles on entity 1 (aligned) and 1 on entity 2 (misaligned).
        # Averaging per-entity before averaging across entities ensures entity 1 and entity 2
        # contribute equally (50/50) to bbc.com's event-level update.
        entity_claims = {
            1: [
                ("bbc.com", "positive", 0.90),
                ("bbc.com", "positive", 0.90),
                ("news18.com", "positive", 0.90),
                ("amarujala.com", "positive", 0.90),
            ],
            2: [
                ("bbc.com", "negative", 0.90),
                ("news18.com", "positive", 0.90),
                ("amarujala.com", "positive", 0.90),
            ],
        }
        state = {}
        aggregate_event_consensus(1, entity_claims, state)

        # Entity 1: all positive 0.9 -> sacred=0.9 -> bbc dev=0 -> align=1.0
        # Entity 2: bbc=-0.9, news18=+0.9, amarujala=+0.9 (equal weights) -> sacred=+0.3 -> bbc dev=1.2 -> align=0.0
        # Event-level alignment for bbc.com = (1.0 + 0.0) / 2 = 0.50 (NOT (1.0+1.0+0.0)/3)
        expected_bbc = (1.0 - EMA_ALPHA) * DEFAULT_TRUST + EMA_ALPHA * 0.50
        self.assertAlmostEqual(state["bbc.com"]["trust"], expected_bbc, places=6)
        self.assertAlmostEqual(compute_alignment(1.2), 0.0, places=6)

    def test_process_batch_event_level_update_and_dedup(self):
        """process_batch deduplicates joined source_id rows and runs event-level updates."""
        t_ev = datetime(2026, 11, 20, 9, 0, 0)
        imp_bbc_1 = SimpleNamespace(
            event_id=1, entity_id=10, source_id="https://www.bbc.com/hindi/a",
            impact_label=ImpactLabel.positive, confidence=0.90,
        )
        imp_news_1 = SimpleNamespace(
            event_id=1, entity_id=10, source_id="https://www.news18.com/a",
            impact_label=ImpactLabel.positive, confidence=0.90,
        )
        imp_bbc_2 = SimpleNamespace(
            event_id=1, entity_id=20, source_id="https://www.bbc.com/hindi/a",
            impact_label=ImpactLabel.positive, confidence=0.90,
        )
        imp_news_2 = SimpleNamespace(
            event_id=1, entity_id=20, source_id="https://www.news18.com/a",
            impact_label=ImpactLabel.positive, confidence=0.90,
        )

        # Simulate duplicate RawPost rows sharing source_id for bbc.com plus None published_at
        rows = [
            (imp_bbc_1, None, t_ev),
            (imp_bbc_1, t_ev, t_ev),  # duplicate outerjoin row
            (imp_news_1, t_ev, t_ev),
            (imp_bbc_2, None, t_ev),
            (imp_news_2, t_ev, t_ev),
        ]

        class _MockQuery:
            def __init__(self, result):
                self._result = result

            def delete(self):
                return 0

            def join(self, *args, **kwargs):
                return self

            def outerjoin(self, *args, **kwargs):
                return self

            def order_by(self, *args, **kwargs):
                return self

            def all(self):
                return self._result

        class _MockSession:
            def __init__(self):
                self.added = []
                self.committed = 0
                self.closed = False

            def query(self, *entities):
                if entities[0] is EventEntityImpact:
                    return _MockQuery(rows)
                return _MockQuery([])

            def add(self, obj):
                self.added.append(obj)

            def commit(self):
                self.committed += 1

            def rollback(self):
                pass

            def close(self):
                self.closed = True

        mock_session = _MockSession()
        with patch("consensus.aggregate.SessionLocal", return_value=mock_session):
            process_batch()

        self.assertTrue(mock_session.closed)
        self.assertEqual(mock_session.committed, 2)
        consensus_rows = [o for o in mock_session.added if isinstance(o, EventEntityConsensus)]
        profile_rows = {o.outlet: o for o in mock_session.added if isinstance(o, SourceProfile)}
        self.assertEqual(len(consensus_rows), 2)
        self.assertTrue(all(r.num_sources == 2 for r in consensus_rows))
        # Both outlets had 2 aligned entities in 1 event -> single EMA update toward 1.0
        expected_trust = (1.0 - EMA_ALPHA) * DEFAULT_TRUST + EMA_ALPHA * 1.0
        self.assertAlmostEqual(profile_rows["bbc.com"].trust_score, expected_trust, places=6)
        self.assertEqual(profile_rows["bbc.com"].total_claims, 2)

    def test_one_outlet_multiple_articles_single_vote(self):
        """One outlet publishing multiple URLs/variants gets only ONE vote per (event, entity)."""
        items = [
            ("https://www.bbc.com/hindi/1", "negative", 0.95),
            ("https://m.bbc.co.uk/hindi/2", "negative", 0.92),
            ("bbc.com", "negative", 0.90),
            ("news18.com", "positive", 0.85),
            ("amarujala.com", "positive", 0.85),
        ]
        collapsed = collapse_outlet_claims(items)
        self.assertEqual(len(collapsed), 3)
        self.assertEqual([c[0] for c in collapsed], ["amarujala.com", "bbc.com", "news18.com"])

        results = aggregate_event_consensus(event_id=1, entity_claims={10: items}, trust_state={})
        self.assertEqual(results[0].num_sources, 3)
        # 2 positive vs 1 negative -> positive wins despite 3 bbc.com articles
        self.assertEqual(results[0].consensus_label, "positive")

    def test_syndicated_articles_discounted_in_consensus(self):
        """4 syndicated copies from distinct outlets must not overwhelm 1 independent report."""
        wire_base = (
            "नई दिल्ली (भाषा): भारतीय रिजर्व बैंक ने रेपो रेट को 6.50 प्रतिशत पर स्थिर रखा। "
            "मौद्रिक नीति समिति ने कहा कि महंगाई को काबू में रखने के लिए सतर्क रुख जरूरी है।"
        )
        syn_a = "आरबीआई का फैसला\n\n" + wire_base
        syn_b = "रेपो रेट अपरिवर्तित\n\n" + wire_base.replace("(भाषा):", "") + " यह भी पढ़ें: ईएमआई अपडेट।"
        syn_c = "ब्याज दरों में बदलाव नहीं\n\n" + wire_base.replace("निर्णय", "फैसला")
        syn_d = "मौद्रिक नीति समीक्षा\n\n" + wire_base + " डिस्क्लेमर: एजेंसी फीड।"
        indep_neg = (
            "कठोर नीति से कर्जदारों को झटका, बैंकिंग मांग सुस्त\n\n"
            "लगातार दसवीं बार ब्याज दरें ऊंची रहने से रियल एस्टेट और ऑटो लोन ग्राहकों पर बोझ बढ़ा है। "
            "उद्योग संगठनों ने नीतिगत दरों में कटौती की उम्मीद जताई थी।"
        )

        entity_claims = {
            10: [
                ("outlet1.in", "positive", 0.90, syn_a),
                ("outlet2.in", "positive", 0.90, syn_b),
                ("outlet3.in", "positive", 0.90, syn_c),
                ("outlet4.in", "positive", 0.90, syn_d),
                ("indep.com", "negative", 0.90, indep_neg),
            ]
        }
        state = {}
        results = aggregate_event_consensus(event_id=1, entity_claims=entity_claims, trust_state=state)
        # 4 syndicated outlets collapse to 1.0 effective cluster vs 1.0 independent -> exact 50/50 split
        self.assertAlmostEqual(results[0].sacred_score, 0.0, places=4)
        self.assertAlmostEqual(results[0].disagreement_score, 1.0 / math.log2(3), places=4)
        self.assertAlmostEqual(state["indep.com"]["trust"], state["outlet1.in"]["trust"], places=6)

        # With 2 independent negative outlets vs 4 syndicated positive copies, negative wins (2 vs 1)
        entity_claims_2v4 = {
            10: entity_claims[10] + [("indep2.com", "negative", 0.90, indep_neg.replace("रियल एस्टेट", "वाहन और मकान"))]
        }
        # Give indep2 distinct independent text on the same event
        indep2_neg = (
            "ऊंची ब्याज दरों से औद्योगिक निवेश पर असर, विकास दर को लेकर चिंता\n\n"
            "विनिर्माण क्षेत्र की कंपनियों ने कहा कि महंगे कर्ज से नए प्रोजेक्ट की लागत बढ़ रही है। "
            "निर्यातकों ने भी पूंजी लागत में कमी की मांग उठाई है।"
        )
        entity_claims_2v4[10][-1] = ("indep2.com", "negative", 0.90, indep2_neg)
        state2 = {}
        res2 = aggregate_event_consensus(event_id=1, entity_claims=entity_claims_2v4, trust_state=state2)
        self.assertEqual(res2[0].consensus_label, "negative")
        self.assertAlmostEqual(res2[0].sacred_score, -0.30, places=4)
        self.assertEqual(state2["indep.com"]["drifts"], 0)
        self.assertEqual(state2["indep2.com"]["drifts"], 0)

    def test_independent_articles_same_event_not_discounted(self):
        """Genuinely independent reports covering the same event retain full weight (1.0)."""
        t1 = (
            "आरबीआई ने रेपो दर 6.50% पर यथावत रखी, कर्जदारों को ईएमआई में राहत नहीं\n\n"
            "रिजर्व बैंक की मौद्रिक नीति समिति ने ब्याज दरों को स्थिर रखने का फैसला किया। "
            "होम लोन ग्राहकों को सस्ती ईएमआई के लिए अगली तिमाही तक इंतजार करना होगा।"
        )
        t2 = (
            "मौद्रिक नीति में ब्याज दर स्थिर रहने से बैंकिंग शेयरों में मिलाजुला कारोबार\n\n"
            "आज घोषित समीक्षा के बाद बैंक निफ्टी में सीमित दायरे में उतार-चढ़ाव देखा गया। "
            "अर्थशास्त्रियों ने जीडीपी ग्रोथ के मजबूत अनुमान का स्वागत किया।"
        )
        t3 = (
            "ब्याज दरें ऊंची रहने से बॉन्ड बाजार और रुपये में स्थिरता\n\n"
            "मुद्रा बाजार के विश्लेषकों के अनुसार केंद्रीय बैंक का यह कदम विदेशी निवेशकों का "
            "भरोसा बनाए रखने में मददगार होगा।"
        )
        factors, indep_clusters = compute_syndication_factors([t1, t2, t3], dedup_method="hybrid")
        self.assertEqual(factors, [1.0, 1.0, 1.0])
        self.assertEqual(indep_clusters, 3)


if __name__ == "__main__":
    unittest.main()
