"""Clustering batch job (Phase 4 + Incremental Centroid Assignment).

Loads embeddings from clustering/embeddings.npz (or RawPost.embedding).
Supports:
- Incremental mode (default): assigns new posts to existing event centroids if
  cosine similarity >= INCREMENTAL_SIM_THRESHOLD, then clusters remaining posts
  with UMAP + HDBSCAN into new events.
- Full rebuild mode (--rebuild): wipes existing events/downstream tables and
  recalculates all clusters from scratch.
"""

import argparse
import logging
import math
import os
import re
from datetime import datetime
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.exc import SQLAlchemyError

from db.models import (
    Event,
    EventEntity,
    EventEntityConsensus,
    EventEntityImpact,
    EventPostMap,
    RawPost,
    SessionLocal,
)
from reproducibility import set_global_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

EMBEDDINGS_FILE = os.path.join("clustering", "embeddings.npz")

# Hyperparameters for small dataset MVP + adaptive temporal windows
UMAP_N_NEIGHBORS = 5
UMAP_N_COMPONENTS = 5
HDBSCAN_MIN_CLUSTER_SIZE = 3
INCREMENTAL_SIM_THRESHOLD = 0.78
DEFAULT_TEMPORAL_WINDOW_HOURS = 168.0  # 7 days default

CATEGORY_TEMPORAL_WINDOWS_HOURS: Dict[str, float] = {
    "flash_market_weather": 72.0,       # 3 days: intraday markets, cyclones, disasters
    "policy_macro_earnings": 168.0,     # 7 days: RBI MPC, budget, MSP, inflation, earnings
    "ongoing_geopolitical_legal": 336.0,# 14 days: court cases, probes, border/diplomatic talks
    "default": DEFAULT_TEMPORAL_WINDOW_HOURS,
}

_FLASH_RE = re.compile(
    r"(?:निफ्टी|सेंसेक्स|शेयर बाजार|तूफान|चक्रवात|भूकंप|अलर्ट|ब्रेकिंग|हादसा|nifty|sensex|cyclone|alert)",
    re.IGNORECASE,
)
_ONGOING_RE = re.compile(
    r"(?:सुप्रीम कोर्ट|हाईकोर्ट|सीबीआई|ईडी|जांच|समझौता|सीमा|वार्ता|संसद|supreme court|cbi|investigation|treaty)",
    re.IGNORECASE,
)
_POLICY_RE = re.compile(
    r"(?:आरबीआई|रेपो|मौद्रिक|बजट|एमएसपी|महंगाई|तिमाही|जीडीपी|rbi|repo|budget|inflation|gdp)",
    re.IGNORECASE,
)


def infer_event_temporal_category(text: str) -> str:
    """Classify event text into a temporal lifecycle category for adaptive windowing."""
    if not text:
        return "default"
    if _FLASH_RE.search(text):
        return "flash_market_weather"
    if _ONGOING_RE.search(text):
        return "ongoing_geopolitical_legal"
    if _POLICY_RE.search(text):
        return "policy_macro_earnings"
    return "default"


def get_temporal_window_hours(
    text: str = "",
    override_hours: Optional[float] = None,
) -> float:
    """Return max allowed time gap (hours) between a post and an existing event."""
    if override_hours is not None:
        return float(override_hours)
    env_raw = os.getenv("INCREMENTAL_TIME_WINDOW_HOURS", "").strip()
    if env_raw:
        try:
            return float(env_raw)
        except ValueError:
            pass
    category = infer_event_temporal_category(text)
    return CATEGORY_TEMPORAL_WINDOWS_HOURS.get(category, DEFAULT_TEMPORAL_WINDOW_HOURS)


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


def assign_to_existing_centroids(
    post_ids: np.ndarray,
    embeddings: np.ndarray,
    event_centroids: Dict[int, np.ndarray],
    threshold: float = INCREMENTAL_SIM_THRESHOLD,
    post_timestamps: Optional[Mapping[int, Optional[datetime]]] = None,
    event_timestamps: Optional[Mapping[int, Optional[datetime]]] = None,
    event_windows_hours: Optional[Mapping[int, float]] = None,
    default_window_hours: Optional[float] = None,
    time_decay_half_life_hours: Optional[float] = None,
) -> Tuple[List[Tuple[int, int, float]], List[int]]:
    """Assign posts to existing event centroids respecting cosine and temporal constraints.

    When `post_timestamps` and `event_timestamps` are provided, candidate events
    whose temporal distance exceeds `event_windows_hours[eid]` (or `default_window_hours`)
    are masked out so recurring multi-month topics are not merged into stale events.
    When timestamps are omitted, falls back cleanly to pure cosine assignment.
    """
    if len(post_ids) == 0 or not event_centroids:
        return [], list(range(len(post_ids)))

    centroid_eids = sorted(event_centroids.keys())
    centroid_matrix = np.vstack([_normalize_vec(event_centroids[eid]) for eid in centroid_eids])
    sim_matrix = cosine_similarity(embeddings, centroid_matrix)

    assigned: List[Tuple[int, int, float]] = []
    unassigned_indices: List[int] = []

    use_temporal = post_timestamps is not None and event_timestamps is not None

    for idx in range(len(post_ids)):
        pid = int(post_ids[idx])
        p_ts = post_timestamps.get(pid) if post_timestamps is not None else None

        best_eid = None
        best_score = -1.0
        best_raw_sim = -1.0

        for col, eid in enumerate(centroid_eids):
            raw_sim = float(sim_matrix[idx, col])
            if raw_sim < threshold:
                continue

            effective_score = raw_sim
            if use_temporal and p_ts is not None:
                e_ts = event_timestamps.get(eid)
                if e_ts is not None:
                    dt_hours = abs((p_ts - e_ts).total_seconds()) / 3600.0
                    max_win = (
                        event_windows_hours[eid]
                        if event_windows_hours and eid in event_windows_hours
                        else default_window_hours
                    )
                    if max_win is not None and max_win >= 0.0 and dt_hours > max_win:
                        continue
                    if time_decay_half_life_hours is not None and time_decay_half_life_hours > 0.0:
                        effective_score = raw_sim * math.exp(
                            -math.log(2.0) * dt_hours / time_decay_half_life_hours
                        )
                        if effective_score < threshold:
                            continue

            if effective_score > best_score:
                best_score = effective_score
                best_raw_sim = raw_sim
                best_eid = eid

        if best_eid is not None:
            assigned.append((best_eid, pid, best_raw_sim))
        else:
            unassigned_indices.append(idx)

    return assigned, unassigned_indices


def _cluster_new_posts(
    session,
    post_ids: np.ndarray,
    embeddings: np.ndarray,
    post_text_map: Dict[int, str],
    post_timestamps: Optional[Mapping[int, Optional[datetime]]] = None,
) -> Tuple[int, int]:
    """Run UMAP + HDBSCAN on unassigned posts and persist new Event + EventPostMap rows."""
    if len(post_ids) < HDBSCAN_MIN_CLUSTER_SIZE:
        logger.info("Only %d unassigned posts (< min_cluster_size=%d); skipping HDBSCAN.", len(post_ids), HDBSCAN_MIN_CLUSTER_SIZE)
        return 0, 0

    seed = set_global_seed()
    n_neighbors = UMAP_N_NEIGHBORS
    if len(post_ids) - 1 < UMAP_N_NEIGHBORS:
        n_neighbors = max(2, min(UMAP_N_NEIGHBORS, len(post_ids) - 1))
        logger.info("Reduced UMAP n_neighbors to %d due to small dataset.", n_neighbors)

    n_components = min(UMAP_N_COMPONENTS, max(2, len(post_ids) - 2))
    logger.info("Running UMAP (n_neighbors=%d, n_components=%d, seed=%d)...", n_neighbors, n_components, seed)
    import hdbscan
    import umap

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        metric="cosine",
        random_state=seed,
    )
    reduced_embeds = reducer.fit_transform(embeddings)

    logger.info("Running HDBSCAN (min_cluster_size=%d)...", HDBSCAN_MIN_CLUSTER_SIZE)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE, metric="euclidean")
    labels = clusterer.fit_predict(reduced_embeds)

    unique_labels = sorted(set(labels))
    cluster_count = len(unique_labels) - (1 if -1 in unique_labels else 0)
    logger.info("Found %d clusters. (Noise points: %d)", cluster_count, list(labels).count(-1))
    if cluster_count == 0:
        return 0, 0

    events_created = 0
    links_created = 0

    for label in unique_labels:
        if label == -1:
            continue

        idx_in_cluster = np.where(labels == label)[0]
        cluster_embeddings = embeddings[idx_in_cluster]
        cluster_post_ids = post_ids[idx_in_cluster]

        centroid = cluster_embeddings.mean(axis=0)
        sims_to_centroid = cosine_similarity(cluster_embeddings, centroid.reshape(1, -1)).flatten()

        best_idx = int(np.argmax(sims_to_centroid))
        rep_post_id = int(cluster_post_ids[best_idx])
        rep_text = post_text_map.get(rep_post_id, "Unknown text")

        cluster_times = [
            post_timestamps.get(int(pid))
            for pid in cluster_post_ids
            if post_timestamps and post_timestamps.get(int(pid)) is not None
        ]
        event_kwargs = {"representative_text": rep_text}
        if cluster_times:
            event_kwargs["created_at"] = min(cluster_times)

        event = Event(**event_kwargs)
        session.add(event)
        session.flush()

        for i, pid in enumerate(cluster_post_ids):
            session.add(
                EventPostMap(
                    event_id=event.event_id,
                    post_id=int(pid),
                    similarity_score=float(sims_to_centroid[i]),
                )
            )
            links_created += 1
        events_created += 1

    return events_created, links_created


def _load_embeddings_for_posts(session) -> Tuple[np.ndarray, np.ndarray, Dict[int, str], Dict[int, Optional[datetime]]]:
    """Load verified embeddings from .npz and/or RawPost.embedding in deterministic order."""
    kept_posts = (
        session.query(
            RawPost.post_id,
            RawPost.cleaned_text,
            RawPost.cleaned_text_hash,
            RawPost.published_at,
            RawPost.embedding,
        )
        .filter(RawPost.status == "kept", RawPost.cleaned_text.is_not(None))
        .order_by(RawPost.post_id)
        .all()
    )
    post_text_map = {int(p.post_id): p.cleaned_text for p in kept_posts}
    post_timestamps = {int(p.post_id): p.published_at for p in kept_posts}

    file_cache: Dict[int, Tuple[np.ndarray, str]] = {}
    if os.path.exists(EMBEDDINGS_FILE):
        data = np.load(EMBEDDINGS_FILE, allow_pickle=False)
        file_pids = data["post_ids"]
        file_embeds = data["embeddings"]
        file_hashes = (
            data["cleaned_text_hashes"].tolist()
            if "cleaned_text_hashes" in data.files
            else [""] * len(file_pids)
        )
        for idx, pid in enumerate(file_pids.tolist()):
            file_cache[int(pid)] = (file_embeds[idx], str(file_hashes[idx]))

    ordered_ids: List[int] = []
    ordered_vecs: List[np.ndarray] = []

    for p in kept_posts:
        pid = int(p.post_id)
        cached = file_cache.get(pid)
        if cached is not None:
            vec, cached_hash = cached
            if not cached_hash or not p.cleaned_text_hash or cached_hash == p.cleaned_text_hash:
                ordered_ids.append(pid)
                ordered_vecs.append(vec)
                continue
            logger.warning("Ignoring stale .npz embedding for post_id=%d (hash mismatch).", pid)
        if p.embedding is not None:
            ordered_ids.append(pid)
            ordered_vecs.append(np.asarray(p.embedding, dtype=float))

    if not ordered_ids and not os.path.exists(EMBEDDINGS_FILE):
        logger.error("Embeddings file not found and no RawPost.embedding rows available: %s", EMBEDDINGS_FILE)
        raise FileNotFoundError(f"Embeddings file not found: {EMBEDDINGS_FILE}")

    if not ordered_ids:
        return np.array([], dtype=int), np.empty((0, 0), dtype=float), post_text_map, post_timestamps

    return np.array(ordered_ids, dtype=int), np.vstack(ordered_vecs), post_text_map, post_timestamps


def process_batch(rebuild: bool = False, window_hours: Optional[float] = None) -> None:
    session = SessionLocal()
    try:
        post_ids, embeddings, post_text_map, post_timestamps = _load_embeddings_for_posts(session)
        if len(post_ids) == 0:
            logger.info("No embeddings to cluster.")
            return

        logger.info("Loaded %d verified embeddings.", len(post_ids))
        embed_lookup = {int(pid): embeddings[i] for i, pid in enumerate(post_ids)}

        existing_events = session.query(Event).all()
        if rebuild and existing_events:
            logger.info("Rebuild requested: clearing existing events and downstream tables...")
            session.query(EventEntityConsensus).delete()
            session.query(EventEntityImpact).delete()
            session.query(EventEntity).delete()
            session.query(EventPostMap).delete()
            session.query(Event).delete()
            session.commit()
            existing_events = []

        if not existing_events:
            events_created, links_created = _cluster_new_posts(
                session, post_ids, embeddings, post_text_map, post_timestamps=post_timestamps
            )
            session.commit()
            logger.info("Created %d events and %d event_post_map links.", events_created, links_created)
            return

        # Incremental mode: compute centroids, event timestamps, and adaptive temporal windows
        existing_links = session.query(EventPostMap).all()
        assigned_post_ids = {lnk.post_id for lnk in existing_links}

        vectors_by_event: Dict[int, List[np.ndarray]] = {}
        latest_ts_by_event: Dict[int, datetime] = {
            ev.event_id: ev.created_at for ev in existing_events if ev.created_at is not None
        }
        event_windows: Dict[int, float] = {
            ev.event_id: get_temporal_window_hours(ev.representative_text, override_hours=window_hours)
            for ev in existing_events
        }

        for lnk in existing_links:
            vec = embed_lookup.get(lnk.post_id)
            if vec is not None:
                vectors_by_event.setdefault(lnk.event_id, []).append(vec)
            pts = post_timestamps.get(lnk.post_id)
            if pts is not None:
                prev_ts = latest_ts_by_event.get(lnk.event_id)
                if prev_ts is None or pts > prev_ts:
                    latest_ts_by_event[lnk.event_id] = pts

        event_centroids = {
            eid: np.mean(vecs, axis=0) for eid, vecs in vectors_by_event.items() if vecs
        }

        unassigned_mask = [i for i, pid in enumerate(post_ids) if int(pid) not in assigned_post_ids]
        if not unassigned_mask:
            logger.info("All %d embedded posts are already assigned to events.", len(post_ids))
            return

        unassigned_ids = post_ids[unassigned_mask]
        unassigned_embeds = embeddings[unassigned_mask]

        attached, leftover_idx = assign_to_existing_centroids(
            unassigned_ids,
            unassigned_embeds,
            event_centroids,
            post_timestamps=post_timestamps,
            event_timestamps=latest_ts_by_event,
            event_windows_hours=event_windows,
            default_window_hours=get_temporal_window_hours("", override_hours=window_hours),
        )
        for eid, pid, sim in attached:
            session.add(EventPostMap(event_id=eid, post_id=pid, similarity_score=sim))

        new_events = 0
        new_links = len(attached)
        if leftover_idx:
            ev_c, lnk_c = _cluster_new_posts(
                session,
                unassigned_ids[leftover_idx],
                unassigned_embeds[leftover_idx],
                post_text_map,
                post_timestamps=post_timestamps,
            )
            new_events += ev_c
            new_links += lnk_c

        session.commit()
        logger.info(
            "Incremental clustering complete: attached %d posts to existing events, created %d new events (%d total links).",
            len(attached),
            new_events,
            new_links,
        )
    except SQLAlchemyError as exc:
        session.rollback()
        logger.error("Database error during clustering: %s", exc)
    finally:
        session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster embedded posts into events.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Wipe existing events and re-cluster all posts from scratch.",
    )
    parser.add_argument(
        "--window-hours",
        type=float,
        default=None,
        help="Override adaptive category temporal window (hours) for incremental assignment.",
    )
    args = parser.parse_args()
    process_batch(rebuild=args.rebuild, window_hours=args.window_hours)


if __name__ == "__main__":
    main()
