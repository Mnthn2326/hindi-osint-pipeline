"""Alert evaluation and notification dispatcher (Slack/Webhook + SMTP Email).

Evaluates:
1. Entities whose Situation Criticality Index >= threshold (default 0.65 / ESCALATING).
2. Media outlets whose governance status is 'blocked' (auto-quarantined).

Dispatches notifications when ALERT_WEBHOOK_URL and/or ALERT_SMTP_HOST + ALERT_EMAIL_TO
are configured in environment variables.
"""

import logging
import os
import smtplib
from collections import defaultdict
from email.message import EmailMessage
from typing import Any, Dict, List, Optional

import requests
from sqlalchemy import and_, or_

from consensus.aggregate import (
    DEFAULT_TRUST,
    TRUST_BLOCK_THRESHOLD,
    compute_narrative_drift,
    compute_sacred_consensus,
    compute_situation_criticality,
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
from ingestion.common import extract_outlet, normalize_outlet_identity

logger = logging.getLogger(__name__)

DEFAULT_ALERT_THRESHOLD = 0.65


def get_alert_threshold() -> float:
    """Return configured criticality threshold for escalating entity alerts."""
    raw = os.getenv("ALERT_CRITICALITY_THRESHOLD", str(DEFAULT_ALERT_THRESHOLD)).strip()
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return DEFAULT_ALERT_THRESHOLD


def evaluate_entity_alerts(
    entity_summaries: List[Dict[str, Any]],
    threshold: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Filter entity criticality summaries into actionable alert dicts."""
    cutoff = get_alert_threshold() if threshold is None else threshold
    alerts: List[Dict[str, Any]] = []
    for item in entity_summaries:
        score = float(item.get("criticality_score", 0.0))
        status = str(item.get("criticality_status", "STABLE"))
        if status == "ESCALATING" or score >= cutoff:
            alerts.append(
                {
                    "alert_type": "ESCALATING_ENTITY",
                    "severity": "high" if score >= 0.75 else "medium",
                    "title": f"{item.get('canonical_name', 'Unknown')} ({status})",
                    "detail": (
                        f"Criticality {score:.2f} | Drift {float(item.get('latest_drift', 0.0)):+.2f}"
                    ),
                    "entity_id": item.get("entity_id"),
                    "score": round(score, 4),
                }
            )
    return alerts


def evaluate_source_alerts(source_profiles: List[Any]) -> List[Dict[str, Any]]:
    """Create alerts for all blocked/quarantined outlets."""
    alerts: List[Dict[str, Any]] = []
    for prof in source_profiles:
        status = getattr(prof, "status", None) if not isinstance(prof, dict) else prof.get("status")
        if status != "blocked":
            continue
        outlet = getattr(prof, "outlet", None) if not isinstance(prof, dict) else prof.get("outlet")
        trust = getattr(prof, "trust_score", 0.0) if not isinstance(prof, dict) else prof.get("trust_score", 0.0)
        drifts = (
            getattr(prof, "drift_incidents", 0)
            if not isinstance(prof, dict)
            else prof.get("drift_incidents", 0)
        )
        alerts.append(
            {
                "alert_type": "QUARANTINED_SOURCE",
                "severity": "medium",
                "title": f"Quarantined outlet: {outlet}",
                "detail": f"Trust {float(trust):.3f} | Drift incidents: {int(drifts)}",
                "outlet": outlet,
                "score": round(1.0 - float(trust), 4),
            }
        )
    return alerts


def collect_active_alerts(db, threshold: Optional[float] = None) -> List[Dict[str, Any]]:
    """Compute all active entity escalation and source quarantine alerts from DB."""
    profiles = db.query(SourceProfile).all()
    profile_map = {p.outlet: p for p in profiles}
    source_alerts = evaluate_source_alerts(profiles)

    entities = (
        db.query(Entity)
        .join(EventEntityConsensus, EventEntityConsensus.entity_id == Entity.entity_id)
        .distinct()
        .all()
    )
    if not entities:
        return source_alerts

    all_rows = (
        db.query(EventEntityImpact, Event, RawPost.published_at)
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
        .all()
    )

    by_entity_event: Dict[int, Dict[int, List[Any]]] = defaultdict(lambda: defaultdict(list))
    event_ts_map: Dict[int, Any] = {}
    seen_alert_impacts = set()
    for imp, ev, pub_at in all_rows:
        ts = pub_at or ev.created_at
        if ev.event_id not in event_ts_map or ts < event_ts_map[ev.event_id]:
            event_ts_map[ev.event_id] = ts
        akey = (imp.entity_id, ev.event_id, getattr(imp, "post_id", None) or imp.source_id)
        if akey in seen_alert_impacts:
            continue
        seen_alert_impacts.add(akey)
        by_entity_event[imp.entity_id][ev.event_id].append(imp)

    all_consensus = db.query(EventEntityConsensus).all()
    consensus_by_event: Dict[int, List[Any]] = defaultdict(list)
    for c in all_consensus:
        consensus_by_event[c.event_id].append(c)

    entity_summaries: List[Dict[str, Any]] = []
    for ent in entities:
        ev_map = by_entity_event.get(ent.entity_id, {})
        if not ev_map:
            continue
        ordered_eids = sorted(ev_map.keys(), key=lambda eid: (event_ts_map[eid], eid))
        sacred_series: List[float] = []
        last_disagreement = 0.0

        for eid in ordered_eids:
            imps = ev_map[eid]
            labels = [
                imp.impact_label.name if hasattr(imp.impact_label, "name") else str(imp.impact_label)
                for imp in imps
            ]
            confs = [imp.confidence if imp.confidence is not None else 0.5 for imp in imps]
            weights = []
            for imp in imps:
                outlet = getattr(imp, "outlet", None) or normalize_outlet_identity(imp.source_id)
                prof = profile_map.get(outlet)
                trust = prof.trust_score if prof else DEFAULT_TRUST
                status = prof.status if prof else "watchlist"
                weights.append(0.0 if (status == "blocked" or trust < TRUST_BLOCK_THRESHOLD) else trust)
            _, sacred_score, disagreement = compute_sacred_consensus(labels, confs, weights=weights)
            sacred_series.append(sacred_score)
            last_disagreement = disagreement

        latest_drift = compute_narrative_drift(sacred_series)
        latest_eid = ordered_eids[-1]
        others = [c for c in consensus_by_event.get(latest_eid, []) if c.entity_id != ent.entity_id]
        spillover = (
            sum(1 for c in others if c.consensus_label == "negative") / len(others)
            if others
            else 0.0
        )
        crit_score, crit_status = compute_situation_criticality(
            neg_severity=max(0.0, -sacred_series[-1]),
            drift_velocity=latest_drift,
            spillover_ratio=spillover,
            disagreement=last_disagreement,
        )
        entity_summaries.append(
            {
                "entity_id": ent.entity_id,
                "canonical_name": ent.canonical_name,
                "criticality_score": crit_score,
                "criticality_status": crit_status,
                "latest_drift": latest_drift,
            }
        )

    entity_alerts = evaluate_entity_alerts(entity_summaries, threshold=threshold)
    combined = entity_alerts + source_alerts
    combined.sort(key=lambda a: (0 if a["severity"] == "high" else 1, -float(a.get("score", 0.0))))
    return combined


def format_alert_message(alerts: List[Dict[str, Any]]) -> str:
    """Format alerts into a readable text summary for Slack/Webhook/Email."""
    lines = [f"[Hindi OSINT Alert] {len(alerts)} active alert(s):"]
    for a in alerts:
        lines.append(f"- [{a['severity'].upper()}] {a['title']}: {a['detail']}")
    return "\n".join(lines)


def send_webhook_alert(webhook_url: str, alerts: List[Dict[str, Any]]) -> bool:
    """Post alert summary to a Slack/Discord/generic webhook URL."""
    if not webhook_url or not alerts:
        return False
    try:
        resp = requests.post(
            webhook_url,
            json={"text": format_alert_message(alerts), "alerts": alerts},
            timeout=5,
        )
        resp.raise_for_status()
        return True
    except Exception as exc:
        logger.warning("Webhook alert dispatch failed: %s", exc)
        return False


def send_email_alert(alerts: List[Dict[str, Any]]) -> bool:
    """Send alert summary via SMTP if ALERT_SMTP_HOST and ALERT_EMAIL_TO are set."""
    smtp_host = os.getenv("ALERT_SMTP_HOST", "").strip()
    email_to = os.getenv("ALERT_EMAIL_TO", "").strip()
    if not smtp_host or not email_to or not alerts:
        return False

    smtp_port = int(os.getenv("ALERT_SMTP_PORT", "587"))
    smtp_user = os.getenv("ALERT_SMTP_USER", "").strip()
    smtp_pass = os.getenv("ALERT_SMTP_PASSWORD", "").strip()
    email_from = os.getenv("ALERT_EMAIL_FROM", smtp_user or "osint-alerts@localhost").strip()

    msg = EmailMessage()
    msg["Subject"] = f"[Hindi OSINT] {len(alerts)} Active Intelligence Alert(s)"
    msg["From"] = email_from
    msg["To"] = email_to
    msg.set_content(format_alert_message(alerts))

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
            if smtp_user and smtp_pass:
                server.starttls()
                server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True
    except Exception as exc:
        logger.warning("Email alert dispatch failed: %s", exc)
        return False


def dispatch_alerts(db=None) -> List[Dict[str, Any]]:
    """Collect active alerts and dispatch to configured notification channels."""
    owns_session = db is None
    session = SessionLocal() if owns_session else db
    try:
        alerts = collect_active_alerts(session)
        if not alerts:
            logger.info("No active alerts to dispatch.")
            return []

        logger.info("Collected %d active alert(s).", len(alerts))
        webhook_url = os.getenv("ALERT_WEBHOOK_URL", "").strip()
        if webhook_url:
            send_webhook_alert(webhook_url, alerts)
        send_email_alert(alerts)
        return alerts
    finally:
        if owns_session:
            session.close()
