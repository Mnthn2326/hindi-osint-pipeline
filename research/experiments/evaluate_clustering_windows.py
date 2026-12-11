"""Controlled evaluation of temporal windows in incremental event clustering.

Investigates fixed temporal windows (24h, 72h, 168h, 336h, unbounded) vs.
category-aware adaptive windows across flash, policy, and ongoing Hindi events.

Usage:
    python -m research.experiments.evaluate_clustering_windows
"""

import json
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure

from clustering.cluster import assign_to_existing_centroids, get_temporal_window_hours


def build_temporal_clustering_scenario() -> Tuple[
    Dict[int, np.ndarray],
    Dict[int, datetime],
    Dict[int, str],
    List[Dict[str, Any]],
]:
    """Build deterministic multi-category stream with recurring and multi-day events."""
    t0 = datetime(2026, 10, 1, 9, 0, 0)

    # Seed existing events (1: Flash Nifty crash, 2: RBI MPC Oct, 3: Supreme Court probe)
    # Unit-norm orthogonal-ish directions per topic
    v_flash = np.array([1.0, 0.0, 0.0, 0.0])
    v_policy = np.array([0.0, 1.0, 0.0, 0.0])
    v_ongoing = np.array([0.0, 0.0, 1.0, 0.0])

    event_centroids = {1: v_flash, 2: v_policy, 3: v_ongoing}
    event_timestamps = {
        1: t0,
        2: t0,
        3: t0,
    }
    event_texts = {
        1: "निफ्टी 50 में आज भारी गिरावट दर्ज की गई।",
        2: "आरबीआई की मौद्रिक नीति समिति ने रेपो रेट पर फैसला लिया।",
        3: "सुप्रीम कोर्ट में नियामकीय जांच पर सुनवाई जारी।",
    }

    # Incoming posts with ground-truth cluster assignment:
    # should_attach_to = existing event_id if same event occurrence, else None (new event)
    def _perturb(base: np.ndarray, noise_vec: np.ndarray) -> np.ndarray:
        v = base + noise_vec
        return v / np.linalg.norm(v)

    incoming = [
        # Flash event: follow-up at +18h (same crash -> attach 1), new crash at +120h / 5d (separate -> None)
        {"post_id": 101, "category": "flash", "dt_hours": 18, "vec": _perturb(v_flash, np.array([0.0, 0.1, 0.0, 0.0])), "gt_event": 1},
        {"post_id": 102, "category": "flash", "dt_hours": 120, "vec": _perturb(v_flash, np.array([0.0, 0.0, 0.1, 0.0])), "gt_event": None},
        # Policy event: follow-up at +96h / 4d (same MPC -> attach 2), Dec MPC at +720h / 30d (separate -> None)
        {"post_id": 103, "category": "policy", "dt_hours": 96, "vec": _perturb(v_policy, np.array([0.1, 0.0, 0.0, 0.0])), "gt_event": 2},
        {"post_id": 104, "category": "policy", "dt_hours": 720, "vec": _perturb(v_policy, np.array([0.0, 0.0, 0.1, 0.0])), "gt_event": None},
        # Ongoing legal probe: follow-up at +240h / 10d (same hearing -> attach 3), unrelated verdict at +960h / 40d (separate -> None)
        {"post_id": 105, "category": "ongoing", "dt_hours": 240, "vec": _perturb(v_ongoing, np.array([0.1, 0.0, 0.0, 0.0])), "gt_event": 3},
        {"post_id": 106, "category": "ongoing", "dt_hours": 960, "vec": _perturb(v_ongoing, np.array([0.0, 0.1, 0.0, 0.0])), "gt_event": None},
    ]
    return event_centroids, event_timestamps, event_texts, incoming


def evaluate_temporal_windows() -> Dict[str, Any]:
    """Compare fixed temporal windows vs. adaptive category-aware windows."""
    centroids, ev_ts, ev_texts, incoming = build_temporal_clustering_scenario()
    post_ids = np.array([p["post_id"] for p in incoming])
    embeddings = np.vstack([p["vec"] for p in incoming])
    post_ts = {p["post_id"]: ev_ts[1] + timedelta(hours=p["dt_hours"]) for p in incoming}

    # Include the 3 seed event anchor posts so false splits from anchor clusters are reflected in ARI
    seed_gt = [1, 2, 3]
    seed_pred = [1, 2, 3]
    gt_labels = seed_gt + [p["gt_event"] if p["gt_event"] is not None else (1000 + p["post_id"]) for p in incoming]

    modes: List[Tuple[str, Optional[float]]] = [
        ("unbounded", None),
        ("fixed_24h", 24.0),
        ("fixed_72h", 72.0),
        ("fixed_168h", 168.0),
        ("fixed_336h", 336.0),
        ("adaptive", -1.0),  # sentinel for category-aware adaptive windows
    ]

    report: Dict[str, Any] = {}
    for name, win in modes:
        if name == "unbounded":
            assigned, _ = assign_to_existing_centroids(post_ids, embeddings, centroids)
        elif name == "adaptive":
            ev_windows = {eid: get_temporal_window_hours(txt) for eid, txt in ev_texts.items()}
            assigned, _ = assign_to_existing_centroids(
                post_ids,
                embeddings,
                centroids,
                post_timestamps=post_ts,
                event_timestamps=ev_ts,
                event_windows_hours=ev_windows,
            )
        else:
            assigned, _ = assign_to_existing_centroids(
                post_ids,
                embeddings,
                centroids,
                post_timestamps=post_ts,
                event_timestamps=ev_ts,
                default_window_hours=win,
            )

        assigned_map = {pid: eid for eid, pid, _ in assigned}
        pred_labels = seed_pred + [assigned_map.get(p["post_id"], 1000 + p["post_id"]) for p in incoming]

        # False merges (recurring separate event merged into old cluster)
        false_merges = sum(
            1 for p in incoming if p["gt_event"] is None and p["post_id"] in assigned_map
        )
        # Multi-day false splits (follow-up of same ongoing event failed to attach)
        false_splits = sum(
            1 for p in incoming if p["gt_event"] is not None and assigned_map.get(p["post_id"]) != p["gt_event"]
        )
        homo, comp, v_meas = homogeneity_completeness_v_measure(gt_labels, pred_labels)
        ari = adjusted_rand_score(gt_labels, pred_labels)

        report[name] = {
            "ari": round(float(ari), 4),
            "homogeneity": round(float(homo), 4),
            "completeness": round(float(comp), 4),
            "v_measure": round(float(v_meas), 4),
            "false_merges": false_merges,
            "false_splits": false_splits,
            "exact_matches": sum(
                1
                for p in incoming
                if (p["gt_event"] is not None and assigned_map.get(p["post_id"]) == p["gt_event"])
                or (p["gt_event"] is None and p["post_id"] not in assigned_map)
            ),
            "total": len(incoming),
        }

    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_temporal_windows(), indent=2))
