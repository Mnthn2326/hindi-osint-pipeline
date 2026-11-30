"""Unit tests for FastAPI endpoint handlers and response schemas in api/main.py."""

import unittest
from datetime import datetime
from types import SimpleNamespace

from fastapi import HTTPException

from api.main import get_event_impacts, list_sources
from db.models import Event, EventEntityConsensus, EventEntityImpact, ImpactLabel, SourceProfile


class _FakeQuery:
    def __init__(self, result):
        self._result = result

    def options(self, *args, **kwargs):
        return self

    def join(self, *args, **kwargs):
        return self

    def filter(self, *args, **kwargs):
        return self

    def order_by(self, *args, **kwargs):
        return self

    def first(self):
        return self._result[0] if self._result else None

    def all(self):
        return self._result


class _FakeDB:
    def __init__(self, responses):
        self._responses = responses

    def query(self, *entities):
        first_entity = entities[0]
        return _FakeQuery(self._responses.get(first_entity, []))


class TestApiMain(unittest.TestCase):
    def test_get_event_impacts_includes_outlet_timestamp_and_entity_type(self):
        ts = datetime(2026, 11, 30, 12, 0, 0)
        event = SimpleNamespace(event_id=1, representative_text="आरबीआई ने रेपो दर स्थिर रखी।")
        entity = SimpleNamespace(entity_id=10, canonical_name="Reserve Bank of India", entity_type="Institution")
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


if __name__ == "__main__":
    unittest.main()
