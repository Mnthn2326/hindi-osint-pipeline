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
import os
from typing import Dict, List, Tuple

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

EMBEDDINGS_FILE = os.path.join("clustering", "embeddings.npz")

# Hyperparameters for small dataset MVP
UMAP_N_NEIGHBORS = 5
UMAP_N_COMPONENTS = 5
HDBSCAN_MIN_CLUSTER_SIZE = 3
INCREMENTAL_SIM_THRESHOLD = 0.78


def assign_to_existing_centroids(
    post_ids: np.ndarray,
    embeddings: np.ndarray,
    event_centroids: Dict[int, np.ndarray],
    threshold: float = INCREMENTAL_SIM_THRESHOLD,
) -> Tuple[List[Tuple[int, int, float]], List[int]]:
    """Assign posts to existing event centroids if cosine similarity >= threshold.

    Returns:
        assigned: list of (event_id, post_id, similarity_score)
        unassigned_indices: list of indices into post_ids/embeddings
    """
    if len(post_ids) == 0 or not event_centroids:
        return [], list(range(len(post_ids)))

    centroid_eids = list(event_centroids.keys())
    centroid_matrix = np.vstack([event_centroids[eid] for eid in centroid_eids])
    sim_matrix = cosine_similarity(embeddings, centroid_matrix)

    assigned: List[Tuple[int, int, float]] = []
    unassigned_indices: List[int] = []

    for idx in range(len(post_ids)):
        best_col = int(np.argmax(sim_matrix[idx]))
        best_sim = float(sim_matrix[idx, best_col])
        if best_sim >= threshold:
            assigned.append((centroid_eids[best_col], int(post_ids[idx]), best_sim))
        else:
            unassigned_indices.append(idx)

    return assigned, unassigned_indices


def _cluster_new_posts(
    session,
    post_ids: np.ndarray,
    embeddings: np.ndarray,
    post_text_map: Dict[int, str],
) -> Tuple[int, int]:
    """Run UMAP + HDBSCAN on unassigned posts and persist new Event + EventPostMap rows."""
    if len(post_ids) < HDBSCAN_MIN_CLUSTER_SIZE:
        logger.info("Only %d unassigned posts (< min_cluster_size=%d); skipping HDBSCAN.", len(post_ids), HDBSCAN_MIN_CLUSTER_SIZE)
        return 0, 0

    n_neighbors = UMAP_N_NEIGHBORS
    if len(post_ids) - 1 < UMAP_N_NEIGHBORS:
        n_neighbors = max(2, min(UMAP_N_NEIGHBORS, len(post_ids) - 1))
        logger.info("Reduced UMAP n_neighbors to %d due to small dataset.", n_neighbors)

    n_components = min(UMAP_N_COMPONENTS, max(2, len(post_ids) - 2))
    logger.info("Running UMAP (n_neighbors=%d, n_components=%d)...", n_neighbors, n_components)
    import hdbscan
    import umap

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        metric="cosine",
        random_state=42,
    )
    reduced_embeds = reducer.fit_transform(embeddings)

    logger.info("Running HDBSCAN (min_cluster_size=%d)...", HDBSCAN_MIN_CLUSTER_SIZE)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE, metric="euclidean")
    labels = clusterer.fit_predict(reduced_embeds)

    unique_labels = set(labels)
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

        event = Event(representative_text=rep_text)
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


def process_batch(rebuild: bool = False) -> None:
    if not os.path.exists(EMBEDDINGS_FILE):
        logger.error("Embeddings file not found: %s", EMBEDDINGS_FILE)
        raise FileNotFoundError(f"Embeddings file not found: {EMBEDDINGS_FILE}")

    data = np.load(EMBEDDINGS_FILE)
    post_ids = data["post_ids"]
    embeddings = data["embeddings"]

    if len(post_ids) == 0:
        logger.info("No embeddings to cluster.")
        return

    logger.info("Loaded %d embeddings.", len(post_ids))
    embed_lookup = {int(pid): embeddings[i] for i, pid in enumerate(post_ids)}

    session = SessionLocal()
    try:
        posts = (
            session.query(RawPost.post_id, RawPost.cleaned_text)
            .filter(RawPost.post_id.in_(post_ids.tolist()))
            .all()
        )
        post_text_map = {p.post_id: p.cleaned_text for p in posts}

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
            events_created, links_created = _cluster_new_posts(session, post_ids, embeddings, post_text_map)
            session.commit()
            logger.info("Created %d events and %d event_post_map links.", events_created, links_created)
            return

        # Incremental mode: compute centroids of existing events and filter unassigned posts
        existing_links = session.query(EventPostMap).all()
        assigned_post_ids = {lnk.post_id for lnk in existing_links}

        vectors_by_event: Dict[int, List[np.ndarray]] = {}
        for lnk in existing_links:
            vec = embed_lookup.get(lnk.post_id)
            if vec is not None:
                vectors_by_event.setdefault(lnk.event_id, []).append(vec)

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
            unassigned_ids, unassigned_embeds, event_centroids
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
    args = parser.parse_args()
    process_batch(rebuild=args.rebuild)


if __name__ == "__main__":
    main()
