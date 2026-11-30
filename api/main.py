"""FastAPI backend (Phase 8)."""

from collections import defaultdict
from datetime import datetime
from typing import List, Optional

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import desc
from sqlalchemy.orm import Session, joinedload

from db.models import (
    Entity,
    Event,
    EventEntityConsensus,
    EventEntityImpact,
    RawPost,
    SessionLocal,
    SourceProfile,
)
from ingestion.news_rss import extract_outlet

app = FastAPI(title="Hindi OSINT Entity Impact API")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class EventOut(BaseModel):
    event_id: int
    representative_text: str


class ImpactSourceOut(BaseModel):
    source_id: str
    outlet: str = "unknown"
    impact_label: str
    confidence: float
    source_text: str
    published_at: Optional[datetime] = None


class EntityConsensusOut(BaseModel):
    entity_id: int
    canonical_name: str
    entity_type: str = "Unknown"
    consensus_label: str
    disagreement_score: float
    num_sources: int
    sources: List[ImpactSourceOut]


class EventDetailOut(BaseModel):
    event_id: int
    representative_text: str
    entities: List[EntityConsensusOut]


class SourceProfileOut(BaseModel):
    outlet: str
    trust_score: float
    status: str
    total_claims: int
    drift_incidents: int
    last_updated: datetime


@app.get("/events", response_model=List[EventOut])
def list_events(db: Session = Depends(get_db)):
    """List all events."""
    events = db.query(Event).order_by(desc(Event.event_id)).all()
    return [{"event_id": e.event_id, "representative_text": e.representative_text} for e in events]


@app.get("/events/{event_id}/impacts", response_model=EventDetailOut)
def get_event_impacts(event_id: int, db: Session = Depends(get_db)):
    """Get full impact and consensus details for an event."""
    event = db.query(Event).filter(Event.event_id == event_id).first()
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")

    # Fetch consensus along with entity in a single query
    consensus_rows = (
        db.query(EventEntityConsensus)
        .options(joinedload(EventEntityConsensus.entity))
        .filter(EventEntityConsensus.event_id == event_id)
        .all()
    )

    # Fetch all impacts, source texts, and timestamps for this event in a single query
    all_impacts = (
        db.query(EventEntityImpact, RawPost.cleaned_text, RawPost.published_at)
        .join(RawPost, EventEntityImpact.source_id == RawPost.source_id)
        .filter(EventEntityImpact.event_id == event_id)
        .all()
    )

    # Group impacts by entity_id
    impacts_by_entity = defaultdict(list)
    for imp, text, published_at in all_impacts:
        impacts_by_entity[imp.entity_id].append((imp, text, published_at))

    entities_out = []

    for c in consensus_rows:
        entity = c.entity
        impacts = impacts_by_entity.get(c.entity_id, [])

        sources_out = []
        for imp, text, published_at in impacts:
            sources_out.append({
                "source_id": imp.source_id,
                "outlet": extract_outlet(imp.source_id),
                "impact_label": imp.impact_label.name,
                "confidence": imp.confidence,
                "source_text": text or "",
                "published_at": published_at,
            })

        entities_out.append({
            "entity_id": c.entity_id,
            "canonical_name": entity.canonical_name,
            "entity_type": entity.entity_type,
            "consensus_label": c.consensus_label,
            "disagreement_score": c.disagreement_score,
            "num_sources": c.num_sources,
            "sources": sources_out,
        })

    return {
        "event_id": event.event_id,
        "representative_text": event.representative_text,
        "entities": entities_out,
    }


@app.get("/sources", response_model=List[SourceProfileOut])
def list_sources(db: Session = Depends(get_db)):
    """List outlet credibility profiles ordered by trust_score descending."""
    profiles = (
        db.query(SourceProfile)
        .order_by(desc(SourceProfile.trust_score), SourceProfile.outlet)
        .all()
    )
    return [
        {
            "outlet": p.outlet,
            "trust_score": p.trust_score,
            "status": p.status,
            "total_claims": p.total_claims,
            "drift_incidents": p.drift_incidents,
            "last_updated": p.last_updated,
        }
        for p in profiles
    ]
