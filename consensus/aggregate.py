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
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy import and_, or_
from sqlalchemy.exc import SQLAlchemyError

from db.models import (
    Event,
    EventEntityConsensus,
    EventEntityImpact,
    RawPost,
    SessionLocal,
    SourceProfile,
)
from ingestion.common import extract_outlet, normalize_outlet_identity
from preprocessing.dedup import DEFAULT_HYBRID_THRESHOLD, cluster_syndicated_articles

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


def compute_weighted_disagreement(
    labels: Sequence[str],
    vote_weights: Sequence[float],
) -> float:
    """Compute normalized Shannon entropy over weighted label counts."""
    if not labels or len(labels) <= 1:
        return 0.0

    weighted_counts: Dict[str, float] = defaultdict(float)
    total = 0.0
    for lbl, vw in zip(labels, vote_weights):
        w = max(0.0, float(vw))
        if w > 0.0:
            weighted_counts[lbl] += w
            total += w

    if total <= 0.0 or len(weighted_counts) <= 1:
        return 0.0

    entropy = 0.0
    for count in weighted_counts.values():
        p = count / total
        if p > 0.0:
            entropy -= p * math.log2(p)

    return min(entropy / MAX_ENTROPY, 1.0)


def compute_sacred_consensus(
    labels: Sequence[str],
    confidences: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    disagreement_threshold: float = MIXED_DISAGREEMENT_THRESHOLD,
    syndication_factors: Optional[Sequence[float]] = None,
) -> Tuple[str, float, float]:
    """Compute trust-weighted consensus label, sacred signed score, and disagreement.

    Blocked/quarantined sources can be passed with weight=0.0 so they do not
    distort the Sacred Timeline. Falls back to equal weights if all weights are 0.
    Optional `syndication_factors` (e.g. 1/m for m-copy syndication clusters)
    prevent duplicate copies from inflating confidence or skewing entropy.
    """
    if not labels:
        return "neutral", 0.0, 0.0

    n = len(labels)
    if syndication_factors is None or len(syndication_factors) != n:
        syn_factors = [1.0] * n
    else:
        syn_factors = [max(0.0, float(s)) for s in syndication_factors]

    if weights is None or len(weights) != n:
        base_weights = [1.0] * n
    else:
        base_weights = [max(0.0, float(w)) for w in weights]
        if sum(base_weights) == 0.0:
            base_weights = [1.0] * n

    effective_weights = [bw * sf for bw, sf in zip(base_weights, syn_factors)]
    if sum(effective_weights) == 0.0:
        effective_weights = [sf if sf > 0.0 else 1.0 for sf in syn_factors]

    active_pairs = [
        (lbl, sf)
        for lbl, bw, sf in zip(labels, base_weights, syn_factors)
        if bw > 0.0 and sf > 0.0
    ]
    if active_pairs:
        active_labels = [p[0] for p in active_pairs]
        active_syn = [p[1] for p in active_pairs]
    else:
        active_labels = list(labels)
        active_syn = syn_factors

    if syndication_factors is not None:
        disagreement = compute_weighted_disagreement(active_labels, active_syn)
    else:
        disagreement = compute_disagreement(active_labels)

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


def compute_alignment(deviation: float) -> float:
    """Map branch deviation in [0.0, 2.0] to bounded alignment in [0.0, 1.0]."""
    # Deviation >= 1.0 (e.g. opposite polarity or extreme claim on neutral) yields 0.0 alignment
    return max(0.0, min(1.0, 1.0 - float(deviation)))


def update_source_trust(
    prev_trust: float,
    deviation: float,
    alpha: float = EMA_ALPHA,
) -> float:
    """Update outlet trust score via Exponential Moving Average of consensus proximity."""
    alignment = compute_alignment(deviation)
    updated = (1.0 - alpha) * float(prev_trust) + alpha * alignment
    return max(0.0, min(1.0, updated))


@dataclass(frozen=True)
class EventConsensusResult:
    """Consensus summary for a single (event_id, entity_id) pair."""

    event_id: int
    entity_id: int
    consensus_label: str
    sacred_score: float
    disagreement_score: float
    num_sources: int


def _ensure_trust_entry(trust_state: Dict[str, Dict[str, float | int]], outlet: str) -> None:
    """Initialize an unseen cold-start outlet with default trust and zero counters."""
    if outlet not in trust_state:
        trust_state[outlet] = {
            "trust": DEFAULT_TRUST,
            "claims": 0,
            "drifts": 0,
        }


def collapse_outlet_claims(
    items: Sequence[Tuple[Any, ...]],
) -> List[Tuple[str, str, float, str]]:
    """Collapse multiple impact rows from the same canonical outlet into 1 vote per outlet.

    Accepts 3-tuples `(outlet, label, conf)` or 4-tuples `(outlet, label, conf, text)`.
    Guarantees a single outlet cannot cast multiple independent votes on the same
    `(event_id, entity_id)` pair.
    """
    grouped: Dict[str, List[Tuple[str, float, str]]] = defaultdict(list)
    for item in items:
        raw_outlet = str(item[0])
        outlet = normalize_outlet_identity(raw_outlet) if ("://" in raw_outlet or raw_outlet.startswith("www.")) else raw_outlet
        lbl = str(item[1])
        conf = float(item[2])
        txt = str(item[3]) if len(item) >= 4 and item[3] is not None else ""
        grouped[outlet].append((lbl, conf, txt))

    collapsed: List[Tuple[str, str, float, str]] = []
    for outlet in sorted(grouped.keys()):
        entries = grouped[outlet]
        if len(entries) == 1:
            lbl, conf, txt = entries[0]
            collapsed.append((outlet, lbl, conf, txt))
            continue

        lbls = [e[0] for e in entries]
        confs = [e[1] for e in entries]
        chosen_label = compute_consensus(lbls, confs)
        chosen_confs = [c for l, c in zip(lbls, confs) if l == chosen_label]
        mean_conf = math.fsum(chosen_confs) / len(chosen_confs)
        rep_text = next((e[2] for e, l in zip(entries, lbls) if l == chosen_label and e[2]), "")
        if not rep_text:
            rep_text = next((e[2] for e in entries if e[2]), "")
        collapsed.append((outlet, chosen_label, mean_conf, rep_text))

    return collapsed


def compute_syndication_factors(
    texts: Sequence[str],
    dedup_method: str = "hybrid",
    dedup_threshold: Optional[float] = None,
) -> Tuple[List[float], int]:
    """Compute per-outlet syndication weights `1/cluster_size` and independent cluster count.

    Articles without text are treated as singleton clusters (factor 1.0) so
    existing model-free inputs remain unaffected.
    """
    n = len(texts)
    if n <= 1:
        return [1.0] * n, n

    indexed_texts = [(idx, t) for idx, t in enumerate(texts) if t and t.strip()]
    if len(indexed_texts) <= 1:
        return [1.0] * n, n

    clusters = cluster_syndicated_articles(
        [t for _, t in indexed_texts],
        method=dedup_method,
        threshold=dedup_threshold,
        body_guard=True,
    )
    factors = [1.0] * n
    for cl in clusters:
        inv_size = 1.0 / len(cl)
        for local_idx in cl:
            orig_idx = indexed_texts[local_idx][0]
            factors[orig_idx] = inv_size

    missing_text_count = n - len(indexed_texts)
    independent_clusters = len(clusters) + missing_text_count
    return factors, independent_clusters


def aggregate_event_consensus(
    event_id: int,
    entity_claims: Mapping[int, Sequence[Tuple[Any, ...]]],
    trust_state: Dict[str, Dict[str, float | int]],
    alpha: float = EMA_ALPHA,
    dedup_method: str = "hybrid",
    dedup_threshold: Optional[float] = None,
) -> List[EventConsensusResult]:
    """Evaluate all entities in a single event, then update source trust once per outlet.

    Uses a frozen pre-event snapshot of `trust_state` across every entity in the event
    so entity processing order cannot alter consensus weights, deviations, or final trust.
    Collapses multiple articles per outlet into one vote and discounts cross-outlet
    syndicated clusters so duplicate/syndicated copies cannot inflate consensus.
    """
    if not entity_claims:
        return []

    collapsed_by_entity: Dict[int, List[Tuple[str, str, float, str]]] = {}
    for entity_id in sorted(entity_claims.keys()):
        items = entity_claims[entity_id]
        if items:
            collapsed_by_entity[entity_id] = collapse_outlet_claims(items)

    if not collapsed_by_entity:
        return []

    # 1. Initialize unseen outlets and freeze pre-event voting weights
    event_outlets = sorted(
        {outlet for items in collapsed_by_entity.values() for outlet, _, _, _ in items}
    )
    for outlet in event_outlets:
        _ensure_trust_entry(trust_state, outlet)

    frozen_weights: Dict[str, float] = {}
    for outlet in event_outlets:
        t = float(trust_state[outlet]["trust"])
        frozen_weights[outlet] = 0.0 if t < TRUST_BLOCK_THRESHOLD else t

    # 2. Score every entity in the event against frozen weights & syndication factors
    results: List[EventConsensusResult] = []
    outlet_entity_alignments: Dict[str, Dict[int, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for entity_id in sorted(collapsed_by_entity.keys()):
        items = collapsed_by_entity[entity_id]
        outlets = [x[0] for x in items]
        labels = [x[1] for x in items]
        confs = [x[2] for x in items]
        texts = [x[3] for x in items]
        weights = [frozen_weights[o] for o in outlets]

        has_texts = sum(1 for t in texts if t and t.strip()) >= 2
        if has_texts:
            syn_factors, independent_count = compute_syndication_factors(
                texts, dedup_method=dedup_method, dedup_threshold=dedup_threshold
            )
            consensus_label, sacred_score, disagreement = compute_sacred_consensus(
                labels, confs, weights=weights, syndication_factors=syn_factors
            )
        else:
            syn_factors = [1.0] * len(items)
            independent_count = len(set(outlets))
            consensus_label, sacred_score, disagreement = compute_sacred_consensus(
                labels, confs, weights=weights
            )

        results.append(
            EventConsensusResult(
                event_id=event_id,
                entity_id=entity_id,
                consensus_label=consensus_label,
                sacred_score=sacred_score,
                disagreement_score=disagreement,
                num_sources=len(items),
            )
        )

        for outlet, lbl, conf, _ in items:
            trust_state[outlet]["claims"] = int(trust_state[outlet]["claims"]) + 1
            if independent_count >= 2:
                s_score = signed_impact(lbl, conf)
                dev = compute_branch_deviation(s_score, sacred_score)
                if is_outlier_branch(dev, independent_count):
                    trust_state[outlet]["drifts"] = int(trust_state[outlet]["drifts"]) + 1
                outlet_entity_alignments[outlet][entity_id].append(compute_alignment(dev))

    # 3. Perform exactly one EMA trust update per corroborated outlet for this event
    for outlet in sorted(outlet_entity_alignments.keys()):
        entity_align_map = outlet_entity_alignments[outlet]
        per_entity_means = [
            math.fsum(entity_align_map[eid]) / len(entity_align_map[eid])
            for eid in sorted(entity_align_map.keys())
        ]
        event_alignment = math.fsum(per_entity_means) / len(per_entity_means)
        effective_deviation = 1.0 - event_alignment
        trust_state[outlet]["trust"] = update_source_trust(
            float(trust_state[outlet]["trust"]),
            effective_deviation,
            alpha=alpha,
        )

    return results


def aggregate_events_chronologically(
    events_claims: Mapping[int, Mapping[int, Sequence[Tuple[Any, ...]]]],
    event_timestamps: Optional[Mapping[int, datetime]] = None,
    trust_state: Optional[Dict[str, Dict[str, float | int]]] = None,
    alpha: float = EMA_ALPHA,
    dedup_method: str = "hybrid",
    dedup_threshold: Optional[float] = None,
) -> Tuple[List[EventConsensusResult], Dict[str, Dict[str, float | int]]]:
    """Process events in chronological order with event-level source trust updates."""
    state: Dict[str, Dict[str, float | int]] = (
        trust_state if trust_state is not None else {}
    )
    ts_map = event_timestamps or {}

    sorted_event_ids = sorted(
        events_claims.keys(),
        key=lambda eid: (ts_map.get(eid, datetime.min), eid),
    )

    all_results: List[EventConsensusResult] = []
    for event_id in sorted_event_ids:
        all_results.extend(
            aggregate_event_consensus(
                event_id=event_id,
                entity_claims=events_claims[event_id],
                trust_state=state,
                alpha=alpha,
                dedup_method=dedup_method,
                dedup_threshold=dedup_threshold,
            )
        )

    return all_results, state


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


def _get_dedup_settings() -> Tuple[str, Optional[float]]:
    method = os.getenv("DEDUP_METHOD", "hybrid").strip().lower() or "hybrid"
    raw_thresh = os.getenv("DEDUP_THRESHOLD", "").strip()
    if not raw_thresh:
        return method, None
    try:
        return method, float(raw_thresh)
    except ValueError:
        return method, None


def process_batch() -> None:
    dedup_method, dedup_threshold = _get_dedup_settings()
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

    try:
        rows = (
            session.query(
                EventEntityImpact,
                RawPost.published_at,
                Event.created_at,
                RawPost.cleaned_text,
                RawPost.outlet,
            )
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
            .order_by(
                EventEntityImpact.event_id,
                EventEntityImpact.entity_id,
                EventEntityImpact.source_id,
            )
            .all()
        )
        if not rows:
            logger.info("No impact records found.")
            return

        events_claims: Dict[int, Dict[int, List[Tuple[str, str, float, str]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        event_timestamps: Dict[int, datetime] = {}
        seen_impacts: set[Tuple[int, int, str, object]] = set()

        for row in rows:
            imp = row[0]
            published_at = row[1]
            event_created_at = row[2]
            cleaned_text = row[3] if len(row) > 3 else ""
            raw_outlet = row[4] if len(row) > 4 else None

            ts = published_at or event_created_at
            if ts is not None:
                prev_ts = event_timestamps.get(imp.event_id)
                if prev_ts is None or ts < prev_ts:
                    event_timestamps[imp.event_id] = ts

            pid_val = getattr(imp, "post_id", None)
            impact_key = (
                (imp.event_id, imp.entity_id, "post", pid_val)
                if pid_val is not None
                else (imp.event_id, imp.entity_id, "src", imp.source_id)
            )
            if impact_key in seen_impacts:
                continue
            seen_impacts.add(impact_key)

            label_str = (
                imp.impact_label.name
                if hasattr(imp.impact_label, "name")
                else str(imp.impact_label)
            )
            outlet = (
                getattr(imp, "outlet", None)
                or raw_outlet
                or normalize_outlet_identity(imp.source_id)
            )
            conf = imp.confidence if imp.confidence is not None else 0.5
            events_claims[imp.event_id][imp.entity_id].append(
                (outlet, label_str, conf, cleaned_text or "")
            )

        consensus_results, trust_state = aggregate_events_chronologically(
            events_claims,
            event_timestamps=event_timestamps,
            dedup_method=dedup_method,
            dedup_threshold=dedup_threshold,
        )

        for res in consensus_results:
            session.add(
                EventEntityConsensus(
                    event_id=res.event_id,
                    entity_id=res.entity_id,
                    consensus_label=res.consensus_label,
                    disagreement_score=res.disagreement_score,
                    num_sources=res.num_sources,
                )
            )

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
            len(consensus_results),
            len(trust_state),
        )

    except SQLAlchemyError as exc:
        session.rollback()
        logger.error("Database error during consensus aggregation: %s", exc)
    finally:
        session.close()


if __name__ == "__main__":
    process_batch()
