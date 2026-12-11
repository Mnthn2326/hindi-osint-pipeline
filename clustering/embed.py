"""Embedding generation batch job (Phase 4).

Reads raw_posts where cleaned_text is not null and status='kept'.
Generates embeddings using l3cube-pune/hindi-sentence-bert-nli.
Stores embeddings in a numpy .npz file (post_ids, embeddings) for 
idempotent runs and later clustering.
"""

import argparse
import hashlib
import logging
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from db.models import RawPost, SessionLocal
from reproducibility import (
    build_hf_load_kwargs,
    get_inference_config,
    log_inference_config,
    set_global_seed,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "l3cube-pune/hindi-sentence-bert-nli")
EMBEDDINGS_FILE = os.path.join("clustering", "embeddings.npz")
DEFAULT_BATCH_SIZE = 32


def _text_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def get_batch_size() -> int:
    """Auto-tune embedding batch size based on CUDA availability."""
    try:
        import torch

        if torch.cuda.is_available():
            return 128
    except Exception:
        pass
    return DEFAULT_BATCH_SIZE


def load_existing_embeddings() -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load existing post_ids and embeddings from disk if available."""
    ids, embeds, _ = load_existing_embedding_cache()
    return ids, embeds


def load_existing_embedding_cache() -> Tuple[np.ndarray, Optional[np.ndarray], Dict[int, str]]:
    """Load post_ids, embeddings, and optional cleaned_text_hashes from disk."""
    if os.path.exists(EMBEDDINGS_FILE):
        try:
            data = np.load(EMBEDDINGS_FILE, allow_pickle=False)
            post_ids = data["post_ids"]
            embeddings = data["embeddings"]
            hashes: Dict[int, str] = {}
            if "cleaned_text_hashes" in data.files:
                for pid, th in zip(post_ids.tolist(), data["cleaned_text_hashes"].tolist()):
                    hashes[int(pid)] = str(th)
            return post_ids, embeddings, hashes
        except Exception as exc:
            logger.warning("Failed to load existing embeddings, starting fresh: %s", exc)
    return np.array([]), None, {}


def save_embeddings(
    post_ids: np.ndarray,
    embeddings: np.ndarray,
    cleaned_text_hashes: Optional[np.ndarray] = None,
) -> None:
    """Save post_ids, embeddings, and optional cleaned_text_hashes to disk."""
    Path(EMBEDDINGS_FILE).parent.mkdir(parents=True, exist_ok=True)
    if cleaned_text_hashes is not None:
        np.savez_compressed(
            EMBEDDINGS_FILE,
            post_ids=post_ids,
            embeddings=embeddings,
            cleaned_text_hashes=cleaned_text_hashes,
        )
    else:
        np.savez_compressed(EMBEDDINGS_FILE, post_ids=post_ids, embeddings=embeddings)
    logger.info("Saved %d embeddings to %s", len(post_ids), EMBEDDINGS_FILE)


def process_batch() -> None:
    cfg = get_inference_config(
        stage="embed",
        model_env="EMBED_MODEL_NAME",
        default_model=MODEL_NAME,
        revision_env="EMBED_MODEL_REVISION",
    )
    set_global_seed(cfg.seed)

    session = SessionLocal()
    try:
        posts = (
            session.query(RawPost.post_id, RawPost.cleaned_text, RawPost.cleaned_text_hash)
            .filter(RawPost.status == "kept", RawPost.cleaned_text.is_not(None))
            .order_by(RawPost.post_id)
            .all()
        )

        if not posts:
            logger.info("No kept posts found to embed.")
            return

        logger.info("Found %d kept posts.", len(posts))

        # Load existing cache and invalidate entries whose text hash changed
        existing_ids, existing_embeds, existing_hashes = load_existing_embedding_cache()
        valid_cache: Dict[int, Tuple[np.ndarray, str]] = {}
        if existing_embeds is not None:
            for idx, pid in enumerate(existing_ids.tolist()):
                pid_int = int(pid)
                valid_cache[pid_int] = (existing_embeds[idx], existing_hashes.get(pid_int, ""))

        to_embed = []
        reused_posts = []
        for p in posts:
            expected_hash = p.cleaned_text_hash or _text_hash(p.cleaned_text)
            cached = valid_cache.get(int(p.post_id))
            if cached is not None and (not cached[1] or cached[1] == expected_hash):
                reused_posts.append((int(p.post_id), cached[0], expected_hash))
            else:
                to_embed.append((p, expected_hash))

        if not to_embed:
            logger.info("All posts are already embedded.")
            return

        logger.info("Need to generate embeddings for %d new/updated posts.", len(to_embed))
        log_inference_config(logger, cfg)
        from sentence_transformers import SentenceTransformer

        load_kwargs = build_hf_load_kwargs(cfg)
        model = SentenceTransformer(cfg.model_name, device=cfg.device, **load_kwargs)
        model.eval()

        new_ids = [int(p.post_id) for p, _ in to_embed]
        new_texts = [p.cleaned_text for p, _ in to_embed]
        new_hashes = [h for _, h in to_embed]

        batch_size = get_batch_size()
        logger.info("Encoding texts in batches of %d...", batch_size)
        new_embeds = model.encode(
            new_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=False,
        )

        combined_by_id: Dict[int, Tuple[np.ndarray, str]] = {
            pid: (vec, th) for pid, vec, th in reused_posts
        }
        for pid, vec, th in zip(new_ids, new_embeds, new_hashes):
            combined_by_id[pid] = (vec, th)

        sorted_ids = sorted(combined_by_id.keys())
        final_ids = np.array(sorted_ids)
        final_embeds = np.vstack([combined_by_id[pid][0] for pid in sorted_ids])
        final_hashes = np.array([combined_by_id[pid][1] for pid in sorted_ids])

        # Persist embeddings to RawPost.embedding in PostgreSQL as well
        embed_by_id = {int(pid): vec.tolist() for pid, vec in zip(new_ids, new_embeds)}
        for post_row in session.query(RawPost).filter(RawPost.post_id.in_(new_ids)).all():
            if post_row.post_id in embed_by_id:
                post_row.embedding = embed_by_id[post_row.post_id]
        session.commit()

        save_embeddings(final_ids, final_embeds, cleaned_text_hashes=final_hashes)
        logger.info("Embedding batch complete.")

    finally:
        session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate embeddings for kept posts.")
    parser.parse_args()
    process_batch()


if __name__ == "__main__":
    main()
