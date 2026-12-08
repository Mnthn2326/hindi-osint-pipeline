"""Unit tests for FastAPI endpoint handlers and response schemas in api/main.py."""

import os
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from api.main import (
    EntityCreateIn,
    SourceStatusUpdateIn,
    create_or_update_entity,
    get_entity_drift,
    get_event_impacts,
    get_pipeline_status,
    get_stats,
    health_check,
    list_alerts,
    list_entities,
    list_entity_events,
    list_events,
    list_sources,
    prometheus_metrics,
    require_api_key,
    search_events,
    update_source_status,
)
from db.models import Entity, Event, EventEntityConsensus, EventEntityImpact, ImpactLabel, RawPost, SourceProfile


class _FakeQuery:
    def __init__(self, result):
        self._result = result

    def options(self, *args, **kwargs):
        return self

    def join(self, *args, **kwargs):
        return self

    def outerjoin(self, *args, **kwargs):
        return self

    def filter(self, *args, **kwargs):
        return self

    def order_by(self, *args, **kwargs):
        return self

    def distinct(self, *args, **kwargs):
        return self

    def offset(self, n):
        self._result = self._result[n:]
        return self

    def limit(self, n):
        self._result = self._result[:n]
        return self

    def count(self):
        return len(self._result)

    def first(self):
        return self._result[0] if self._result else None

    def all(self):
        return self._result


class _FakeDB:
    def __init__(self, responses):
        self._responses = responses
        self.committed = False

    def query(self, *entities):
        first_entity = entities[0]
        return _FakeQuery(self._responses.get(first_entity, []))

    def execute(self, *args, **kwargs):
        return 1

    def commit(self):
        self.committed = True


class TestApiMain(unittest.TestCase):
    def test_get_event_impacts_includes_outlet_timestamp_and_entity_type(self):
        ts = datetime(2026, 11, 30, 12, 0, 0)
        event = SimpleNamespace(event_id=1, representative_text="आरबीआई ने रेपो दर स्थिर रखी।")
        entity = SimpleNamespace(
            entity_id=10,
            canonical_name="Reserve Bank of India",
            entity_type="Institution",
            aliases=["आरबीआई"],
        )
        consensus = SimpleNamespace(
            entity_id=10,
            entity=entity,
            consensus_label="neutral",
            disagreement_score=0.0,
            num_sources=1,
        )
        impact = SimpleNamespace(
            entity_id=10,
            source_id="https://www.bbc.com/hindi/articles/123",
            impact_label=ImpactLabel.neutral,
            confidence=0.91,
        )

        db = _FakeDB(
            {
                Event: [event],
                EventEntityConsensus: [consensus],
                EventEntityImpact: [(impact, "आरबीआई ने रेपो दर में बदलाव नहीं किया।", ts)],
            }
        )

        res = get_event_impacts(1, db=db)
        self.assertEqual(res["event_id"], 1)
        self.assertEqual(len(res["entities"]), 1)
        ent = res["entities"][0]
        self.assertEqual(ent["entity_type"], "Institution")
        src = ent["sources"][0]
        self.assertEqual(src["outlet"], "bbc.com")
        self.assertEqual(src["published_at"], ts)
        self.assertEqual(src["evidence_sentence"], "आरबीआई ने रेपो दर में बदलाव नहीं किया।")

    def test_get_event_impacts_404(self):
        db = _FakeDB({Event: []})
        with self.assertRaises(HTTPException) as ctx:
            get_event_impacts(999, db=db)
        self.assertEqual(ctx.exception.status_code, 404)

    def test_list_sources(self):
        ts = datetime(2026, 11, 30, 12, 0, 0)
        profiles = [
            SimpleNamespace(
                outlet="bbc.com",
                trust_score=0.85,
                status="authenticated",
                total_claims=12,
                drift_incidents=1,
                last_updated=ts,
            )
        ]
        db = _FakeDB({SourceProfile: profiles})
        res = list_sources(db=db)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["outlet"], "bbc.com")
        self.assertEqual(res[0]["status"], "authenticated")

    def test_list_entities(self):
        entities = [
            SimpleNamespace(entity_id=10, canonical_name="Reserve Bank of India", entity_type="Institution")
        ]
        db = _FakeDB({Entity: entities})
        res = list_entities(db=db)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["canonical_name"], "Reserve Bank of India")

    def test_get_entity_drift_timeline_and_outlier(self):
        t1 = datetime(2026, 11, 28, 10, 0, 0)
        t2 = datetime(2026, 11, 29, 10, 0, 0)
        entity = SimpleNamespace(
            entity_id=10,
            canonical_name="Reserve Bank of India",
            entity_type="Institution",
            aliases=["आरबीआई"],
        )
        e1 = SimpleNamespace(event_id=1, representative_text="आरबीआई बैठक।", created_at=t1)
        e2 = SimpleNamespace(event_id=2, representative_text="आरबीआई नीति।", created_at=t2)
        imp1 = SimpleNamespace(
            event_id=1, entity_id=10, source_id="https://www.bbc.com/hindi/1", impact_label=ImpactLabel.neutral, confidence=0.8
        )
        imp2 = SimpleNamespace(
            event_id=2, entity_id=10, source_id="https://www.bbc.com/hindi/2", impact_label=ImpactLabel.positive, confidence=0.9
        )
        imp3 = SimpleNamespace(
            event_id=2, entity_id=10, source_id="https://fakespin.example.com/1", impact_label=ImpactLabel.negative, confidence=0.95
        )
        profiles = [
            SimpleNamespace(outlet="bbc.com", trust_score=0.85, status="authenticated"),
            SimpleNamespace(outlet="fakespin.example.com", trust_score=0.25, status="blocked"),
        ]
        db = _FakeDB(
            {
                Entity: [entity],
                EventEntityImpact: [
                    (imp1, e1, "आरबीआई ने बैठक की।", t1),
                    (imp2, e2, "आरबीआई से बैंकों को राहत।", t2),
                    (imp3, e2, "आरबीआई पर संकट का दावा।", t2),
                ],
                SourceProfile: profiles,
                EventEntityConsensus: [],
            }
        )

        res = get_entity_drift(10, db=db)
        self.assertEqual(len(res["timeline"]), 2)
        self.assertGreater(res["timeline"][1]["sacred_score"], 0.8)
        self.assertLess(res["timeline"][1]["raw_score"], res["timeline"][1]["sacred_score"])
        self.assertEqual(res["outlier_count"], 1)
        self.assertEqual(res["criticality_status"], "IMPROVING")

    def test_update_source_status_and_pipeline_status(self):
        ts = datetime(2026, 11, 30, 12, 0, 0)
        profile = SimpleNamespace(
            outlet="bbc.com",
            trust_score=0.80,
            status="authenticated",
            total_claims=10,
            drift_incidents=0,
            last_updated=ts,
        )
        db = _FakeDB({SourceProfile: [profile]})
        res = update_source_status("bbc.com", SourceStatusUpdateIn(status="blocked"), db=db)
        self.assertTrue(db.committed)
        self.assertEqual(res["status"], "blocked")

        with self.assertRaises(HTTPException) as ctx:
            update_source_status("bbc.com", SourceStatusUpdateIn(status="invalid"), db=db)
        self.assertEqual(ctx.exception.status_code, 400)

        p_stat = get_pipeline_status()
        self.assertIn(p_stat["state"], {"idle", "running", "completed", "failed"})

    def test_pagination_search_health_stats_and_auth(self):
        t1 = datetime(2026, 11, 28, 10, 0, 0)
        events = [
            SimpleNamespace(event_id=3, representative_text="तीसरी घटना"),
            SimpleNamespace(event_id=2, representative_text="दूसरी घटना"),
            SimpleNamespace(event_id=1, representative_text="पहली घटना"),
        ]
        entity = SimpleNamespace(entity_id=10, canonical_name="Reserve Bank of India", entity_type="Institution")
        cons = SimpleNamespace(consensus_label="neutral", disagreement_score=0.0, num_sources=2)
        db = _FakeDB(
            {
                Event: [(SimpleNamespace(event_id=3, representative_text="तीसरी घटना", created_at=t1), cons)],
                Entity: [entity],
                RawPost: [1, 2],
                SourceProfile: [1],
            }
        )

        self.assertEqual(health_check(db=db), {"status": "ok", "database": "connected"})
        stats = get_stats(db=db)
        self.assertEqual(stats["raw_posts"], 2)
        self.assertEqual(stats["sources"], 1)

        ent_events = list_entity_events(10, limit=10, offset=0, db=db)
        self.assertEqual(len(ent_events), 1)
        self.assertEqual(ent_events[0]["consensus_label"], "neutral")

        db_events = _FakeDB({Event: list(events)})
        paged = list_events(limit=2, offset=1, from_date=None, to_date=None, db=db_events)
        self.assertEqual([e["event_id"] for e in paged], [2, 1])

        searched = search_events(q="दूसरी", limit=10, offset=0, db=_FakeDB({Event: list(events)}))
        self.assertEqual(len(searched), 3)  # FakeQuery ignores ilike filter; verifies handler wiring

        with patch.dict(os.environ, {"OSINT_API_KEY": "secret-key"}):
            require_api_key("secret-key")
            with self.assertRaises(HTTPException) as ctx:
                require_api_key("wrong-key")
            self.assertEqual(ctx.exception.status_code, 401)

    def test_list_alerts_includes_quarantined_sources(self):
        db = _FakeDB(
            {
                SourceProfile: [
                    SimpleNamespace(
                        outlet="spin.example.com",
                        status="blocked",
                        trust_score=0.15,
                        drift_incidents=5,
                    )
                ],
                Entity: [],
            }
        )
        alerts = list_alerts(threshold=0.65, db=db)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["alert_type"], "QUARANTINED_SOURCE")

    def test_prometheus_metrics_and_entity_upsert(self):
        existing_ent = SimpleNamespace(
            entity_id=7,
            canonical_name="SEBI",
            entity_type="Regulator",
            aliases=["सेबी"],
        )
        db = _FakeDB(
            {
                RawPost: [1, 2, 3],
                Event: [1],
                Entity: [existing_ent],
                SourceProfile: [SimpleNamespace(status="blocked")],
            }
        )
        metrics_txt = prometheus_metrics(db=db)
        self.assertIn("osint_raw_posts_total 3", metrics_txt)
        self.assertIn("osint_sources_blocked_total 1", metrics_txt)

        updated = create_or_update_entity(
            EntityCreateIn(canonical_name="SEBI", entity_type="Regulator", aliases=["SEBI", "सेबी"]),
            db=db,
        )
        self.assertTrue(db.committed)
        self.assertEqual(updated["entity_id"], 7)
        self.assertIn("SEBI", existing_ent.aliases)


if __name__ == "__main__":
    unittest.main()
