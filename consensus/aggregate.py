"""Consensus aggregation, narrative drift, and source trust engine (Phase 7+).

Computes:
1. Normalized Shannon entropy disagreement score.
2. Trust-weighted Sacred Consensus trajectory and `mixed` thresholding.
3. Cross-source branch deviation and outlier detection.
4. Time-decayed Exponential Moving Average (EMA) source trust updates
   persisted to `source_profiles` (`authenticated` / `watchlist` / `blocked`).
5. Temporal narrative drift and Situation Criticality Index.
"""

import logging
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from sqlalchemy.exc import SQLAlchemyError

from db.models import (
    EventEntityConsensus,
    EventEntityImpact,
    RawPost,
    SessionLocal,
    SourceProfile,
)
from ingestion.common import extract_outlet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Max possible classes output by our zero-shot NLI (positive, negative, neutral)
MAX_CLASSES = 3
MAX_ENTROPY = math.log2(MAX_CLASSES)

# Source Trust EMA & Governance Thresholds
DEFAULT_TRUST = 0.50
EMA_ALPHA = 0.15
TRUST_AUTH_THRESHOLD = 0.65
TRUST_BLOCK_THRESHOLD = 0.40
BRANCH_DEVIATION_THRESHOLD = 0.85
MIXED_DISAGREEMENT_THRESHOLD = 0.65


def signed_impact(label: str, confidence: float) -> float:
    """Map (impact_label, confidence) to a signed score in [-1.0, +1.0]."""
    conf = max(0.0, min(1.0, float(confidence)))
    norm = (label or "").lower()
    if norm == "positive":
        return conf
    if norm == "negative":
        return -conf
    return 0.0


def compute_disagreement(labels: List[str]) -> float:
    """Compute normalized Shannon entropy over the label distribution.

    0.0 = Full agreement (all same label)
    1.0 = Maximally split across the 3 classes
    """
    if not labels or len(labels) <= 1:
        return 0.0

    counts = Counter(labels)
    total = sum(counts.values())

    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)

    score = entropy / MAX_ENTROPY
    return min(score, 1.0)


def compute_consensus(labels: List[str], confidences: List[float]) -> str:
    """Compute majority vote. Ties are broken by highest average confidence."""
    if not labels:
        return "neutral"

    label_counts = defaultdict(int)
    label_conf_sum = defaultdict(float)

    for lbl, conf in zip(labels, confidences):
        label_counts[lbl] += 1
        label_conf_sum[lbl] += conf

    max_count = max(label_counts.values())
    candidates = [lbl for lbl, count in label_counts.items() if count == max_count]

    if len(candidates) == 1:
        return candidates[0]

    best_label = candidates[0]
    best_avg_conf = -1.0
    for lbl in candidates:
        avg_conf = label_conf_sum[lbl] / label_counts[lbl]
        if avg_conf > best_avg_conf:
            best_avg_conf = avg_conf
            best_label = lbl

    return best_label


def compute_sacred_consensus(
    labels: Sequence[str],
    confidences: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    disagreement_threshold: float = MIXED_DISAGREEMENT_THRESHOLD,
) -> Tuple[str, float, float]:
    """Compute trust-weighted consensus label, sacred signed score, and disagreement.

    Blocked/quarantined sources can be passed with weight=0.0 so they do not
    distort the Sacred Timeline. Falls back to equal weights if all weights are 0.
    """
    if not labels:
        return "neutral", 0.0, 0.0

    n = len(labels)
    if weights is None or len(weights) != n:
        effective_weights = [1.0] * n
    else:
        effective_weights = [max(0.0, float(w)) for w in weights]
        if sum(effective_weights) == 0.0:
            effective_weights = [1.0] * n

    active_labels = [lbl for lbl, w in zip(labels, effective_weights) if w > 0.0]
    disagreement = compute_disagreement(active_labels if active_labels else list(labels))

    total_weight = sum(effective_weights)
    sacred_score = sum(
        signed_impact(lbl, conf) * w
        for lbl, conf, w in zip(labels, confidences, effective_weights)
    ) / total_weight

    if disagreement >= disagreement_threshold and len(set(active_labels)) >= 2:
        return "mixed", sacred_score, disagreement

    weighted_votes: Dict[str, float] = defaultdict(float)
    weighted_conf_sum: Dict[str, float] = defaultdict(float)
    for lbl, conf, w in zip(labels, confidences, effective_weights):
        weighted_votes[lbl] += w
        weighted_conf_sum[lbl] += w * conf

    max_vote = max(weighted_votes.values())
    candidates = [lbl for lbl, v in weighted_votes.items() if math.isclose(v, max_vote)]
    if len(candidates) == 1:
        return candidates[0], sacred_score, disagreement

    best_label = max(candidates, key=lambda lbl: weighted_conf_sum[lbl] / max(weighted_votes[lbl], 1e-9))
    return best_label, sacred_score, disagreement


def compute_branch_deviation(source_signed_score: float, sacred_score: float) -> float:
    """Absolute deviation in [0.0, 2.0] between a source's stance and Sacred Consensus."""
    return min(2.0, abs(float(source_signed_score) - float(sacred_score)))


def is_outlier_branch(
    deviation: float,
    num_outlets: int,
    threshold: float = BRANCH_DEVIATION_THRESHOLD,
) -> bool:
    """Flag whether a source forms a drifted outlier branch on a corroborated event."""
    return num_outlets >= 2 and deviation >= threshold


def classify_source_status(trust_score: float) -> str:
    """Map trust_score in [0, 1] to governance status."""
    if trust_score >= TRUST_AUTH_THRESHOLD:
        return "authenticated"
    if trust_score >= TRUST_BLOCK_THRESHOLD:
        return "watchlist"
    return "blocked"


def update_source_trust(
    prev_trust: float,
    deviation: float,
    alpha: float = EMA_ALPHA,
) -> float:
    """Update outlet trust score via Exponential Moving Average of consensus proximity."""
    # Deviation >= 1.0 (e.g. opposite polarity or extreme claim on neutral) yields 0.0 alignment
    alignment = max(0.0, min(1.0, 1.0 - float(deviation)))
    updated = (1.0 - alpha) * float(prev_trust) + alpha * alignment
    return max(0.0, min(1.0, updated))


def compute_narrative_drift(trajectory: Sequence[float]) -> float:
    """Compute latest temporal narrative drift (I_t - I_{t-1}) from an ordered series."""
    if len(trajectory) < 2:
        return 0.0
    return float(trajectory[-1]) - float(trajectory[-2])


def compute_situation_criticality(
    neg_severity: float,
    drift_velocity: float,
    spillover_ratio: float,
    disagreement: float,
) -> Tuple[float, str]:
    """Compute normalized Situation Criticality Index in [0, 1] and status label.

    Args:
        neg_severity: Share/intensity of negative impacts on the entity in [0, 1].
        drift_velocity: Recent narrative drift (negative = worsening).
        spillover_ratio: Fraction of other entities in the event also turning negative in [0, 1].
        disagreement: Normalized entropy disagreement in [0, 1].
    """
    neg = max(0.0, min(1.0, float(neg_severity)))
    worsening = max(0.0, min(1.0, -float(drift_velocity)))
    spill = max(0.0, min(1.0, float(spillover_ratio)))
    disagr = max(0.0, min(1.0, float(disagreement)))

    score = 0.35 * neg + 0.25 * worsening + 0.20 * spill + 0.20 * disagr
    score = max(0.0, min(1.0, score))

    if score >= 0.65:
        status = "ESCALATING"
    elif disagr >= MIXED_DISAGREEMENT_THRESHOLD:
        status = "CONTESTED"
    elif float(drift_velocity) >= 0.15:
        status = "IMPROVING"
    else:
        status = "STABLE"

    return score, status


def process_batch() -> None:
    session = SessionLocal()
    try:
        logger.info("Clearing existing consensus and rebuilding source profiles...")
        session.query(EventEntityConsensus).delete()
        session.query(SourceProfile).delete()
        session.commit()
    except Exception as exc:
        logger.error("Failed to wipe old consensus/profiles: %s", exc)
        session.rollback()
        session.close()
        raise RuntimeError(f"Failed to wipe old consensus/profiles: {exc}") from exc

    rows = (
        session.query(EventEntityImpact, RawPost.published_at)
        .outerjoin(RawPost, EventEntityImpact.source_id == RawPost.source_id)
        .all()
    )
    if not rows:
        logger.info("No impact records found.")
        session.close()
        return

    groups = defaultdict(list)
    event_timestamps: Dict[int, datetime] = {}

    for imp, published_at in rows:
        label_str = imp.impact_label.name if hasattr(imp.impact_label, "name") else str(imp.impact_label)
        outlet = extract_outlet(imp.source_id)
        conf = imp.confidence if imp.confidence is not None else 0.5
        groups[(imp.event_id, imp.entity_id)].append((outlet, label_str, conf))
        if published_at is not None:
            prev_ts = event_timestamps.get(imp.event_id)
            if prev_ts is None or published_at < prev_ts:
                event_timestamps[imp.event_id] = published_at

    # Process chronologically by event timestamp for deterministic EMA trust updates
    sorted_keys = sorted(
        groups.keys(),
        key=lambda k: (event_timestamps.get(k[0], datetime.min), k[0], k[1]),
    )

    trust_state: Dict[str, Dict[str, float | int]] = {}
    total_consensus = 0

    try:
        for event_id, entity_id in sorted_keys:
            items = groups[(event_id, entity_id)]
            outlets = [x[0] for x in items]
            labels = [x[1] for x in items]
            confs = [x[2] for x in items]

            weights = []
            for outlet in outlets:
                if outlet not in trust_state:
                    trust_state[outlet] = {
                        "trust": DEFAULT_TRUST,
                        "claims": 0,
                        "drifts": 0,
                    }
                t = float(trust_state[outlet]["trust"])
                weights.append(0.0 if t < TRUST_BLOCK_THRESHOLD else t)

            consensus_label, sacred_score, disagreement = compute_sacred_consensus(
                labels, confs, weights=weights
            )

            # Update source trust on corroborated multi-outlet claims
            distinct_outlets = len(set(outlets))
            for outlet, lbl, conf in items:
                trust_state[outlet]["claims"] = int(trust_state[outlet]["claims"]) + 1
                if distinct_outlets >= 2:
                    s_score = signed_impact(lbl, conf)
                    dev = compute_branch_deviation(s_score, sacred_score)
                    if is_outlier_branch(dev, distinct_outlets):
                        trust_state[outlet]["drifts"] = int(trust_state[outlet]["drifts"]) + 1
                    trust_state[outlet]["trust"] = update_source_trust(
                        float(trust_state[outlet]["trust"]), dev
                    )

            row = EventEntityConsensus(
                event_id=event_id,
                entity_id=entity_id,
                consensus_label=consensus_label,
                disagreement_score=disagreement,
                num_sources=len(labels),
            )
            session.add(row)
            total_consensus += 1

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        for outlet, state in trust_state.items():
            t_score = float(state["trust"])
            profile = SourceProfile(
                outlet=outlet,
                trust_score=t_score,
                status=classify_source_status(t_score),
                total_claims=int(state["claims"]),
                drift_incidents=int(state["drifts"]),
                last_updated=now,
            )
            session.add(profile)

        session.commit()
        logger.info(
            "Generated %d consensus records and updated %d source profiles.",
            total_consensus,
            len(trust_state),
        )

    except SQLAlchemyError as exc:
        session.rollback()
        logger.error("Database error during consensus aggregation: %s", exc)
    finally:
        session.close()


if __name__ == "__main__":
    process_batch()
