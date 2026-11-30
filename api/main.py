"""FastAPI backend (Phase 8)."""

from collections import defaultdict
from datetime import datetime
from threading import Lock
from typing import Dict, List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import desc
from sqlalchemy.orm import Session, joinedload

from consensus.aggregate import (
    DEFAULT_TRUST,
    TRUST_BLOCK_THRESHOLD,
    compute_branch_deviation,
    compute_narrative_drift,
    compute_sacred_consensus,
    compute_situation_criticality,
    is_outlier_branch,
    signed_impact,
)
from db.models import (
    Entity,
    Event,
    EventEntityConsensus,
    EventEntityImpact,
    RawPost,
    SessionLocal,
    SourceProfile,
)
from impact.evidence import extract_evidence_sentence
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
    evidence_sentence: str = ""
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


class EntitySummaryOut(BaseModel):
    entity_id: int
    canonical_name: str
    entity_type: str


class DriftSourcePointOut(BaseModel):
    outlet: str
    source_status: str
    impact_label: str
    confidence: float
    signed_score: float
    deviation: float
    is_outlier: bool
    evidence_sentence: str


class DriftPointOut(BaseModel):
    event_id: int
    timestamp: datetime
    representative_text: str
    raw_score: float
    sacred_score: float
    consensus_label: str
    disagreement_score: float
    sources: List[DriftSourcePointOut]


class EntityDriftOut(BaseModel):
    entity_id: int
    canonical_name: str
    entity_type: str
    latest_drift: float
    criticality_score: float
    criticality_status: str
    outlier_count: int
    timeline: List[DriftPointOut]


class SourceStatusUpdateIn(BaseModel):
    status: str


class PipelineStatusOut(BaseModel):
    state: str
    last_started_at: Optional[datetime] = None
    last_finished_at: Optional[datetime] = None
    last_error: Optional[str] = None


_VALID_SOURCE_STATUSES = {"authenticated", "watchlist", "blocked"}
_pipeline_lock = Lock()
_pipeline_state: Dict[str, Optional[object]] = {
    "state": "idle",
    "last_started_at": None,
    "last_finished_at": None,
    "last_error": None,
}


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
        aliases = [entity.canonical_name] + (entity.aliases or [])
        impacts = impacts_by_entity.get(c.entity_id, [])

        sources_out = []
        for imp, text, published_at in impacts:
            clean_txt = text or ""
            sources_out.append({
                "source_id": imp.source_id,
                "outlet": extract_outlet(imp.source_id),
                "impact_label": imp.impact_label.name,
                "confidence": imp.confidence,
                "source_text": clean_txt,
                "evidence_sentence": extract_evidence_sentence(clean_txt, aliases),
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


@app.get("/entities", response_model=List[EntitySummaryOut])
def list_entities(db: Session = Depends(get_db)):
    """List entities that appear in at least one event consensus record."""
    entities = (
        db.query(Entity)
        .join(EventEntityConsensus, EventEntityConsensus.entity_id == Entity.entity_id)
        .distinct()
        .order_by(Entity.canonical_name)
        .all()
    )
    return [
        {
            "entity_id": e.entity_id,
            "canonical_name": e.canonical_name,
            "entity_type": e.entity_type,
        }
        for e in entities
    ]


@app.get("/entities/{entity_id}/drift", response_model=EntityDriftOut)
def get_entity_drift(entity_id: int, db: Session = Depends(get_db)):
    """Compute Sacred vs. Unpruned narrative drift timeline and criticality for an entity."""
    entity = db.query(Entity).filter(Entity.entity_id == entity_id).first()
    if not entity:
        raise HTTPException(status_code=404, detail="Entity not found")

    rows = (
        db.query(EventEntityImpact, Event, RawPost.cleaned_text, RawPost.published_at)
        .join(Event, Event.event_id == EventEntityImpact.event_id)
        .outerjoin(RawPost, EventEntityImpact.source_id == RawPost.source_id)
        .filter(EventEntityImpact.entity_id == entity_id)
        .all()
    )

    if not rows:
        return {
            "entity_id": entity.entity_id,
            "canonical_name": entity.canonical_name,
            "entity_type": entity.entity_type,
            "latest_drift": 0.0,
            "criticality_score": 0.0,
            "criticality_status": "STABLE",
            "outlier_count": 0,
            "timeline": [],
        }

    profiles = {p.outlet: p for p in db.query(SourceProfile).all()}
    aliases = [entity.canonical_name] + (entity.aliases or [])

    grouped = defaultdict(list)
    event_meta = {}
    for imp, event, cleaned_text, published_at in rows:
        ts = published_at or event.created_at
        grouped[event.event_id].append((imp, cleaned_text or "", ts))
        if event.event_id not in event_meta:
            event_meta[event.event_id] = (event.representative_text, ts)
        elif ts < event_meta[event.event_id][1]:
            event_meta[event.event_id] = (event.representative_text, ts)

    ordered_event_ids = sorted(grouped.keys(), key=lambda eid: (event_meta[eid][1], eid))

    timeline = []
    sacred_series = []
    outlier_count = 0

    for eid in ordered_event_ids:
        rep_text, event_ts = event_meta[eid]
        items = grouped[eid]
        labels = [imp.impact_label.name for imp, _, _ in items]
        confs = [imp.confidence if imp.confidence is not None else 0.5 for imp, _, _ in items]
        outlets = [extract_outlet(imp.source_id) for imp, _, _ in items]

        weights = []
        statuses = []
        for outlet in outlets:
            prof = profiles.get(outlet)
            trust = prof.trust_score if prof else DEFAULT_TRUST
            status = prof.status if prof else "watchlist"
            statuses.append(status)
            weights.append(0.0 if (status == "blocked" or trust < TRUST_BLOCK_THRESHOLD) else trust)

        raw_score = sum(signed_impact(l, c) for l, c in zip(labels, confs)) / len(labels)
        consensus_label, sacred_score, disagreement = compute_sacred_consensus(
            labels, confs, weights=weights
        )
        sacred_series.append(sacred_score)

        distinct_outlets = len(set(outlets))
        source_points = []
        for (imp, txt, _), outlet, status, lbl, conf in zip(items, outlets, statuses, labels, confs):
            s_score = signed_impact(lbl, conf)
            dev = compute_branch_deviation(s_score, sacred_score)
            outlier = status == "blocked" or is_outlier_branch(dev, distinct_outlets)
            if outlier:
                outlier_count += 1
            source_points.append({
                "outlet": outlet,
                "source_status": status,
                "impact_label": lbl,
                "confidence": conf,
                "signed_score": s_score,
                "deviation": dev,
                "is_outlier": outlier,
                "evidence_sentence": extract_evidence_sentence(txt, aliases),
            })

        timeline.append({
            "event_id": eid,
            "timestamp": event_ts,
            "representative_text": rep_text,
            "raw_score": raw_score,
            "sacred_score": sacred_score,
            "consensus_label": consensus_label,
            "disagreement_score": disagreement,
            "sources": source_points,
        })

    latest_drift = compute_narrative_drift(sacred_series)
    latest_point = timeline[-1]
    latest_event_id = latest_point["event_id"]

    # Cross-entity spillover in the latest event
    other_consensus = (
        db.query(EventEntityConsensus)
        .filter(
            EventEntityConsensus.event_id == latest_event_id,
            EventEntityConsensus.entity_id != entity_id,
        )
        .all()
    )
    if other_consensus:
        neg_others = sum(1 for c in other_consensus if c.consensus_label == "negative")
        spillover_ratio = neg_others / len(other_consensus)
    else:
        spillover_ratio = 0.0

    neg_severity = max(0.0, -latest_point["sacred_score"])
    crit_score, crit_status = compute_situation_criticality(
        neg_severity=neg_severity,
        drift_velocity=latest_drift,
        spillover_ratio=spillover_ratio,
        disagreement=latest_point["disagreement_score"],
    )

    return {
        "entity_id": entity.entity_id,
        "canonical_name": entity.canonical_name,
        "entity_type": entity.entity_type,
        "latest_drift": latest_drift,
        "criticality_score": crit_score,
        "criticality_status": crit_status,
        "outlier_count": outlier_count,
        "timeline": timeline,
    }


@app.post("/sources/{outlet}/status", response_model=SourceProfileOut)
def update_source_status(
    outlet: str,
    body: SourceStatusUpdateIn,
    db: Session = Depends(get_db),
):
    """Manually override an outlet's governance status (authenticated/watchlist/blocked)."""
    new_status = body.status.strip().lower()
    if new_status not in _VALID_SOURCE_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status '{body.status}'. Must be one of {sorted(_VALID_SOURCE_STATUSES)}.",
        )

    profile = db.query(SourceProfile).filter(SourceProfile.outlet == outlet).first()
    if not profile:
        raise HTTPException(status_code=404, detail=f"Source '{outlet}' not found")

    profile.status = new_status
    profile.last_updated = datetime.utcnow()
    db.commit()

    return {
        "outlet": profile.outlet,
        "trust_score": profile.trust_score,
        "status": profile.status,
        "total_claims": profile.total_claims,
        "drift_incidents": profile.drift_incidents,
        "last_updated": profile.last_updated,
    }


def _run_pipeline_task() -> None:
    from pipeline_runner import run_once

    try:
        run_once()
        with _pipeline_lock:
            _pipeline_state["state"] = "completed"
            _pipeline_state["last_finished_at"] = datetime.utcnow()
            _pipeline_state["last_error"] = None
    except Exception as exc:
        with _pipeline_lock:
            _pipeline_state["state"] = "failed"
            _pipeline_state["last_finished_at"] = datetime.utcnow()
            _pipeline_state["last_error"] = str(exc)


@app.get("/pipeline/status", response_model=PipelineStatusOut)
def get_pipeline_status():
    """Return current status of background automated pipeline runs."""
    with _pipeline_lock:
        return dict(_pipeline_state)


@app.post("/pipeline/run", response_model=PipelineStatusOut)
def trigger_pipeline_run(background_tasks: BackgroundTasks):
    """Trigger an end-to-end pipeline run in the background."""
    with _pipeline_lock:
        if _pipeline_state["state"] == "running":
            return dict(_pipeline_state)
        _pipeline_state["state"] = "running"
        _pipeline_state["last_started_at"] = datetime.utcnow()
        _pipeline_state["last_error"] = None

    background_tasks.add_task(_run_pipeline_task)
    with _pipeline_lock:
        return dict(_pipeline_state)
