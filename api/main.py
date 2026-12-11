"""FastAPI backend (Phase 8)."""

import hmac
import json
import os
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from threading import Lock
from typing import Deque, Dict, List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from sqlalchemy import and_, desc, or_, text
from sqlalchemy.orm import Session, joinedload

from alerts.notify import collect_active_alerts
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
    PipelineRun,
    RawPost,
    SessionLocal,
    SourceProfile,
)
from impact.evidence import extract_evidence_sentence
from ingestion.common import extract_outlet, normalize_outlet_identity

def _utc_now() -> datetime:
    """Return current naive UTC datetime matching Postgres DateTime columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


app = FastAPI(
    title="Hindi OSINT Entity Impact API",
    description="Event clustering, entity impact NLI, Sacred Consensus, and source quarantine API.",
    version="1.1.0",
)

_cors_origins_raw = os.getenv("CORS_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _cors_origins_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce X-API-Key on mutating endpoints when OSINT_API_KEY is configured."""
    expected = os.getenv("OSINT_API_KEY", "").strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


_rate_lock = Lock()
_rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)


def rate_limit(request: Request) -> None:
    """Simple sliding-window per-IP rate limiter (default: 120 req/min)."""
    limit = int(os.getenv("API_RATE_LIMIT_PER_MIN", "120"))
    if limit <= 0:
        return
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    cutoff = now - 60.0
    with _rate_lock:
        bucket = _rate_buckets[client_ip]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")
        bucket.append(now)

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


class EntityCreateIn(BaseModel):
    canonical_name: str
    entity_type: str
    aliases: List[str] = []


class EntityCandidateOut(BaseModel):
    mention: str
    count: int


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


class HealthOut(BaseModel):
    status: str
    database: str


class StatsOut(BaseModel):
    raw_posts: int
    events: int
    entities: int
    sources: int
    pipeline_state: str


class EntityEventOut(BaseModel):
    event_id: int
    representative_text: str
    created_at: datetime
    consensus_label: str
    disagreement_score: float
    num_sources: int


class AlertOut(BaseModel):
    alert_type: str
    severity: str
    title: str
    detail: str
    entity_id: Optional[int] = None
    outlet: Optional[str] = None
    score: float


@app.get("/alerts", response_model=List[AlertOut], tags=["Alerts"])
def list_alerts(
    threshold: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
):
    """Return active entity escalation and source quarantine alerts."""
    return collect_active_alerts(db, threshold=threshold)


@app.get("/health", response_model=HealthOut, tags=["System"])
def health_check(db: Session = Depends(get_db)):
    """Health check endpoint verifying API and database connectivity."""
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except Exception:
        raise HTTPException(status_code=503, detail="Database unavailable")


@app.get("/stats", response_model=StatsOut, tags=["System"])
def get_stats(db: Session = Depends(get_db)):
    """Return high-level pipeline entity and event counts."""
    with _pipeline_lock:
        p_state = str(_pipeline_state.get("state", "idle"))
    return {
        "raw_posts": db.query(RawPost).count(),
        "events": db.query(Event).count(),
        "entities": db.query(Entity).count(),
        "sources": db.query(SourceProfile).count(),
        "pipeline_state": p_state,
    }


@app.get("/metrics", response_class=PlainTextResponse, tags=["System"])
def prometheus_metrics(db: Session = Depends(get_db)):
    """Expose Prometheus text-format metrics for scraping by Prometheus/Grafana."""
    raw_posts_count = db.query(RawPost).count()
    events_count = db.query(Event).count()
    entities_count = db.query(Entity).count()
    sources_count = db.query(SourceProfile).count()
    blocked_count = db.query(SourceProfile).filter(SourceProfile.status == "blocked").count()
    with _pipeline_lock:
        is_running = 1 if _pipeline_state.get("state") == "running" else 0

    lines = [
        "# HELP osint_raw_posts_total Total raw posts ingested",
        "# TYPE osint_raw_posts_total gauge",
        f"osint_raw_posts_total {raw_posts_count}",
        "# HELP osint_events_total Total clustered events",
        "# TYPE osint_events_total gauge",
        f"osint_events_total {events_count}",
        "# HELP osint_entities_total Total tracked entities",
        "# TYPE osint_entities_total gauge",
        f"osint_entities_total {entities_count}",
        "# HELP osint_sources_total Total media source profiles",
        "# TYPE osint_sources_total gauge",
        f"osint_sources_total {sources_count}",
        "# HELP osint_sources_blocked_total Total quarantined media outlets",
        "# TYPE osint_sources_blocked_total gauge",
        f"osint_sources_blocked_total {blocked_count}",
        "# HELP osint_pipeline_running Whether a background pipeline run is active (1/0)",
        "# TYPE osint_pipeline_running gauge",
        f"osint_pipeline_running {is_running}",
    ]
    return "\n".join(lines) + "\n"


@app.get("/events", response_model=List[EventOut], tags=["Events"])
def list_events(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    from_date: Optional[datetime] = Query(default=None),
    to_date: Optional[datetime] = Query(default=None),
    db: Session = Depends(get_db),
):
    """List events with pagination and optional date-range filtering."""
    query = db.query(Event)
    if from_date is not None:
        query = query.filter(Event.created_at >= from_date)
    if to_date is not None:
        query = query.filter(Event.created_at <= to_date)
    events = query.order_by(desc(Event.event_id)).offset(offset).limit(limit).all()
    return [{"event_id": e.event_id, "representative_text": e.representative_text} for e in events]


@app.get("/events/search", response_model=List[EventOut], tags=["Events"])
def search_events(
    q: str = Query(..., min_length=1),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    """Search events by keyword in representative text."""
    term = f"%{q.strip()}%"
    events = (
        db.query(Event)
        .filter(Event.representative_text.ilike(term))
        .order_by(desc(Event.event_id))
        .offset(offset)
        .limit(limit)
        .all()
    )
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
        .join(
            RawPost,
            or_(
                and_(
                    EventEntityImpact.post_id.is_not(None),
                    EventEntityImpact.post_id == RawPost.post_id,
                ),
                and_(
                    EventEntityImpact.post_id.is_(None),
                    EventEntityImpact.source_id == RawPost.source_id,
                ),
            ),
        )
        .filter(EventEntityImpact.event_id == event_id)
        .all()
    )

    # Group impacts by entity_id (deduped against legacy source_id fan-out)
    impacts_by_entity = defaultdict(list)
    seen_event_impacts = set()
    for imp, text, published_at in all_impacts:
        ikey = (imp.entity_id, getattr(imp, "post_id", None) or imp.source_id)
        if ikey in seen_event_impacts:
            continue
        seen_event_impacts.add(ikey)
        impacts_by_entity[imp.entity_id].append((imp, text, published_at))

    entities_out = []

    for c in consensus_rows:
        entity = c.entity
        aliases = [entity.canonical_name] + (entity.aliases or [])
        impacts = impacts_by_entity.get(c.entity_id, [])

        sources_out = []
        for imp, text, published_at in impacts:
            clean_txt = text or ""
            outlet = getattr(imp, "outlet", None) or normalize_outlet_identity(imp.source_id)
            stored_evidence = getattr(imp, "evidence_sentence", None)
            sources_out.append({
                "source_id": imp.source_id,
                "outlet": outlet,
                "impact_label": imp.impact_label.name,
                "confidence": imp.confidence,
                "source_text": clean_txt,
                "evidence_sentence": stored_evidence or extract_evidence_sentence(clean_txt, aliases),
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


@app.post(
    "/entities",
    response_model=EntitySummaryOut,
    tags=["Entities"],
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
)
def create_or_update_entity(body: EntityCreateIn, db: Session = Depends(get_db)):
    """Create a new canonical entity or merge aliases into an existing one."""
    canonical = body.canonical_name.strip()
    etype = body.entity_type.strip()
    if not canonical or not etype:
        raise HTTPException(status_code=400, detail="canonical_name and entity_type are required")

    aliases = list(dict.fromkeys([a.strip() for a in ([canonical] + body.aliases) if a and a.strip()]))
    existing = db.query(Entity).filter(Entity.canonical_name == canonical).first()
    if existing:
        merged = list(dict.fromkeys((existing.aliases or []) + aliases))
        existing.entity_type = etype
        existing.aliases = merged
        db.commit()
        return {
            "entity_id": existing.entity_id,
            "canonical_name": existing.canonical_name,
            "entity_type": existing.entity_type,
        }

    ent = Entity(canonical_name=canonical, entity_type=etype, aliases=aliases)
    db.add(ent)
    db.commit()
    return {
        "entity_id": ent.entity_id,
        "canonical_name": ent.canonical_name,
        "entity_type": ent.entity_type,
    }


@app.get("/entities/candidates", response_model=List[EntityCandidateOut], tags=["Entities"])
def list_entity_candidates():
    """Return frequent unmatched NER mentions discovered during entity extraction."""
    path = os.path.join("entities", "discovered_candidates.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


@app.get("/entities/{entity_id}/events", response_model=List[EntityEventOut], tags=["Entities"])
def list_entity_events(
    entity_id: int,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    """List all events involving a specific entity along with consensus summary."""
    entity = db.query(Entity).filter(Entity.entity_id == entity_id).first()
    if not entity:
        raise HTTPException(status_code=404, detail="Entity not found")

    rows = (
        db.query(Event, EventEntityConsensus)
        .join(EventEntityConsensus, EventEntityConsensus.event_id == Event.event_id)
        .filter(EventEntityConsensus.entity_id == entity_id)
        .order_by(desc(Event.created_at), desc(Event.event_id))
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [
        {
            "event_id": ev.event_id,
            "representative_text": ev.representative_text,
            "created_at": ev.created_at,
            "consensus_label": cons.consensus_label,
            "disagreement_score": cons.disagreement_score,
            "num_sources": cons.num_sources,
        }
        for ev, cons in rows
    ]


@app.get("/entities/{entity_id}/drift", response_model=EntityDriftOut, tags=["Entities"])
def get_entity_drift(entity_id: int, db: Session = Depends(get_db)):
    """Compute Sacred vs. Unpruned narrative drift timeline and criticality for an entity."""
    entity = db.query(Entity).filter(Entity.entity_id == entity_id).first()
    if not entity:
        raise HTTPException(status_code=404, detail="Entity not found")

    rows = (
        db.query(EventEntityImpact, Event, RawPost.cleaned_text, RawPost.published_at)
        .join(Event, Event.event_id == EventEntityImpact.event_id)
        .outerjoin(
            RawPost,
            or_(
                and_(
                    EventEntityImpact.post_id.is_not(None),
                    EventEntityImpact.post_id == RawPost.post_id,
                ),
                and_(
                    EventEntityImpact.post_id.is_(None),
                    EventEntityImpact.source_id == RawPost.source_id,
                ),
            ),
        )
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
    seen_drift_impacts = set()
    for imp, event, cleaned_text, published_at in rows:
        ts = published_at or event.created_at
        if event.event_id not in event_meta:
            event_meta[event.event_id] = (event.representative_text, ts)
        elif ts < event_meta[event.event_id][1]:
            event_meta[event.event_id] = (event.representative_text, ts)

        dkey = (event.event_id, getattr(imp, "post_id", None) or imp.source_id)
        if dkey in seen_drift_impacts:
            continue
        seen_drift_impacts.add(dkey)
        grouped[event.event_id].append((imp, cleaned_text or "", ts))

    ordered_event_ids = sorted(grouped.keys(), key=lambda eid: (event_meta[eid][1], eid))

    timeline = []
    sacred_series = []
    outlier_count = 0

    for eid in ordered_event_ids:
        rep_text, event_ts = event_meta[eid]
        items = grouped[eid]
        labels = [imp.impact_label.name for imp, _, _ in items]
        confs = [imp.confidence if imp.confidence is not None else 0.5 for imp, _, _ in items]
        outlets = [getattr(imp, "outlet", None) or normalize_outlet_identity(imp.source_id) for imp, _, _ in items]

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


@app.post(
    "/sources/{outlet}/status",
    response_model=SourceProfileOut,
    tags=["Sources"],
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
)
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
    profile.last_updated = _utc_now()
    db.commit()

    return {
        "outlet": profile.outlet,
        "trust_score": profile.trust_score,
        "status": profile.status,
        "total_claims": profile.total_claims,
        "drift_incidents": profile.drift_incidents,
        "last_updated": profile.last_updated,
    }


def _update_pipeline_run_record(run_id: Optional[int], state: str, error: Optional[str] = None) -> None:
    if run_id is None:
        return
    session = SessionLocal()
    try:
        rec = session.query(PipelineRun).filter(PipelineRun.run_id == run_id).first()
        if rec:
            rec.state = state
            rec.finished_at = _utc_now()
            rec.error_message = error
            session.commit()
    except Exception:
        session.rollback()
    finally:
        session.close()


def _run_pipeline_task(run_id: Optional[int] = None) -> None:
    from pipeline_runner import run_once

    try:
        run_once()
        with _pipeline_lock:
            _pipeline_state["state"] = "completed"
            _pipeline_state["last_finished_at"] = _utc_now()
            _pipeline_state["last_error"] = None
        _update_pipeline_run_record(run_id, "completed")
    except Exception as exc:
        with _pipeline_lock:
            _pipeline_state["state"] = "failed"
            _pipeline_state["last_finished_at"] = _utc_now()
            _pipeline_state["last_error"] = str(exc)
        _update_pipeline_run_record(run_id, "failed", str(exc))


@app.get("/pipeline/status", response_model=PipelineStatusOut)
def get_pipeline_status():
    """Return current status of background automated pipeline runs."""
    with _pipeline_lock:
        return dict(_pipeline_state)


@app.post(
    "/pipeline/run",
    response_model=PipelineStatusOut,
    tags=["Pipeline"],
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
)
def trigger_pipeline_run(background_tasks: BackgroundTasks):
    """Trigger an end-to-end pipeline run in the background."""
    with _pipeline_lock:
        if _pipeline_state["state"] == "running":
            return dict(_pipeline_state)
        started = _utc_now()
        _pipeline_state["state"] = "running"
        _pipeline_state["last_started_at"] = started
        _pipeline_state["last_error"] = None

    run_id: Optional[int] = None
    session = SessionLocal()
    try:
        rec = PipelineRun(state="running", started_at=started)
        session.add(rec)
        session.commit()
        run_id = rec.run_id
    except Exception:
        session.rollback()
    finally:
        session.close()

    background_tasks.add_task(_run_pipeline_task, run_id)
    with _pipeline_lock:
        return dict(_pipeline_state)
