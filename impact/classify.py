"""Impact classification batch job (Phase 6).

For each (event, entity) pair, predicts the impact on the entity
for all posts linked to the event using zero-shot classification.
Saves results into event_entity_impact.

Assumption per rules.md §1 (idempotency):
Wipes existing `event_entity_impact` before processing batch to allow safe re-runs.
"""

import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy.exc import SQLAlchemyError

from db.models import (
    Entity,
    EventEntity,
    EventEntityConsensus,
    EventEntityImpact,
    EventPostMap,
    RawPost,
    SessionLocal,
)
from impact.evidence import VALID_CONTEXT_MODES, extract_entity_context
from ingestion.common import normalize_outlet_identity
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

MODEL_NAME = os.getenv("NLI_MODEL_NAME", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
DEFAULT_CONTEXT_MODE = os.getenv("IMPACT_CONTEXT_MODE", "full").strip().lower() or "full"
DEFAULT_TEMPLATE_LANG = os.getenv("IMPACT_TEMPLATE_LANG", "hi").strip().lower() or "hi"

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
HINDI_CANDIDATE_LABELS = ["सकारात्मक", "नकारात्मक", "तटस्थ"]
ENGLISH_CANDIDATE_LABELS = ["positive", "negative", "neutral"]


def map_label(label: str) -> str:
    """Map Hindi or English NLI outputs to the canonical Postgres enum string."""
    norm = (label or "").strip().lower()
    if label == "सकारात्मक" or norm == "positive":
        return "positive"
    if label == "नकारात्मक" or norm == "negative":
        return "negative"
    if label == "तटस्थ" or norm == "neutral":
        return "neutral"
    return "neutral"


def extract_class_probabilities(
    labels: Sequence[str],
    scores: Sequence[float],
) -> Dict[str, float]:
    """Return normalized probabilities keyed by {'positive', 'negative', 'neutral'}."""
    probs = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
    for lbl, sc in zip(labels, scores):
        mapped = map_label(lbl)
        probs[mapped] = float(sc)
    return probs


def compute_continuous_sentiment(labels: Sequence[str], scores: Sequence[float]) -> float:
    """Compute signed sentiment intensity P(positive) - P(negative) in [-1.0, +1.0]."""
    probs = extract_class_probabilities(labels, scores)
    return max(-1.0, min(1.0, probs["positive"] - probs["negative"]))


def resolve_hypothesis_config(
    canonical_name: str,
    aliases: Sequence[str] = (),
    template_lang: str = "hi",
) -> Tuple[str, List[str]]:
    """Build (hypothesis_template, candidate_labels) in Hindi or English."""
    lang = (template_lang or "hi").strip().lower()
    if lang == "en":
        return (
            f"This event has a {{}} impact on {canonical_name}.",
            list(ENGLISH_CANDIDATE_LABELS),
        )
    if lang == "hi":
        hindi_alias = next(
            (a.strip() for a in aliases if a and _DEVANAGARI_RE.search(a)),
            canonical_name,
        )
        return (
            f"इस घटना का {hindi_alias} पर {{}} प्रभाव है।",
            list(HINDI_CANDIDATE_LABELS),
        )
    raise ValueError(f"Unsupported template_lang '{template_lang}'. Expected 'hi' or 'en'.")


def classify_texts_for_entity(
    classifier: Any,
    texts: Sequence[str],
    canonical_name: str,
    aliases: Sequence[str] = (),
    context_mode: str = "full",
    template_lang: str = "hi",
    window_before: int = 1,
    window_after: int = 1,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """Run entity-conditioned NLI on texts, returning predictions, intensity, and evidence."""
    if context_mode not in VALID_CONTEXT_MODES:
        raise ValueError(f"Invalid context_mode '{context_mode}'.")
    if not texts:
        return []

    entity_aliases = list(dict.fromkeys([canonical_name] + list(aliases)))
    contexts = [
        extract_entity_context(
            t,
            entity_aliases,
            mode=context_mode,
            window_before=window_before,
            window_after=window_after,
        )
        for t in texts
    ]
    premises = [ctx.context_text or t for ctx, t in zip(contexts, texts)]
    template, candidate_labels = resolve_hypothesis_config(
        canonical_name, aliases=aliases, template_lang=template_lang
    )

    raw_results = classifier(
        premises,
        candidate_labels,
        hypothesis_template=template,
        batch_size=batch_size,
    )
    if isinstance(raw_results, dict):
        raw_results = [raw_results]

    outputs: List[Dict[str, Any]] = []
    for ctx, res in zip(contexts, raw_results):
        labels = res["labels"]
        scores = [float(s) for s in res["scores"]]
        probs = extract_class_probabilities(labels, scores)
        outputs.append(
            {
                "labels": labels,
                "scores": scores,
                "impact_label": map_label(labels[0]),
                "confidence": float(scores[0]),
                "sentiment_score": compute_continuous_sentiment(labels, scores),
                "probs": probs,
                "evidence_sentence": ctx.evidence_sentence,
                "context_text": ctx.context_text,
                "context_mode": context_mode,
                "has_direct_mention": ctx.has_direct_mention,
            }
        )
    return outputs


def select_representative_outlet_impacts(
    posts: Sequence[Any],
    results: Sequence[Dict[str, Any]],
) -> List[Tuple[Any, str, Dict[str, Any]]]:
    """Select at most one representative prediction per canonical outlet for an (event, entity).

    Resolves outlet independently of URL (preferring `post.outlet` when set) and keeps
    the highest-confidence prediction per outlet (ties broken by lowest post_id).
    """
    best_by_outlet: Dict[str, Tuple[Any, str, Dict[str, Any]]] = {}
    for post, res in zip(posts, results):
        outlet = getattr(post, "outlet", None) or normalize_outlet_identity(
            getattr(post, "source_id", ""),
            source_type=getattr(post, "source_type", ""),
        )
        conf = float(res["scores"][0])
        pid = int(getattr(post, "post_id", 0) or 0)
        if outlet not in best_by_outlet:
            best_by_outlet[outlet] = (post, outlet, res)
            continue
        prev_post, _, prev_res = best_by_outlet[outlet]
        prev_conf = float(prev_res["scores"][0])
        prev_pid = int(getattr(prev_post, "post_id", 0) or 0)
        if conf > prev_conf or (conf == prev_conf and pid < prev_pid):
            best_by_outlet[outlet] = (post, outlet, res)

    return [best_by_outlet[o] for o in sorted(best_by_outlet.keys())]


def process_batch(
    context_mode: Optional[str] = None,
    template_lang: Optional[str] = None,
) -> None:
    effective_mode = (context_mode or DEFAULT_CONTEXT_MODE).strip().lower()
    effective_lang = (template_lang or DEFAULT_TEMPLATE_LANG).strip().lower()
    if effective_mode not in VALID_CONTEXT_MODES:
        raise ValueError(f"Unsupported context_mode '{effective_mode}'.")

    session = SessionLocal()
    try:
        logger.info("Clearing existing event_entity_impact and downstream consensus for batch run...")
        session.query(EventEntityConsensus).delete()
        session.query(EventEntityImpact).delete()
        session.commit()
    except Exception as e:
        logger.error("Failed to wipe old impacts: %s", e)
        session.rollback()
        session.close()
        raise RuntimeError(f"Failed to wipe old impacts: {e}") from e

    try:
        pairs = session.query(EventEntity).all()
        if not pairs:
            logger.info("No event-entity pairs found.")
            return

        cfg = get_inference_config(
            stage="impact_nli",
            model_env="NLI_MODEL_NAME",
            default_model=MODEL_NAME,
            revision_env="NLI_MODEL_REVISION",
        )
        set_global_seed(cfg.seed)
        log_inference_config(logger, cfg)
        logger.info(
            "Loading NLI model %s (context_mode=%s, template_lang=%s)...",
            cfg.model_name,
            effective_mode,
            effective_lang,
        )
        try:
            from transformers import pipeline

            load_kwargs = build_hf_load_kwargs(cfg)
            device_idx = 0 if cfg.device == "cuda" else -1
            classifier = pipeline(
                "zero-shot-classification",
                model=cfg.model_name,
                device=device_idx,
                **load_kwargs,
            )
        except Exception as e:
            logger.error("Failed to load NLI model: %s", e)
            raise RuntimeError(f"Failed to load NLI model {cfg.model_name}: {e}") from e

        total_impacts = 0
        posts_by_event = {}

        logger.info("Classifying %d event-entity pairs...", len(pairs))

        for idx, ee in enumerate(pairs, 1):
            entity = session.query(Entity).filter_by(entity_id=ee.entity_id).first()
            if not entity:
                continue

            if ee.event_id not in posts_by_event:
                posts_by_event[ee.event_id] = (
                    session.query(RawPost)
                    .join(EventPostMap, EventPostMap.post_id == RawPost.post_id)
                    .filter(EventPostMap.event_id == ee.event_id)
                    .order_by(RawPost.post_id)
                    .all()
                )

            linked_posts = posts_by_event[ee.event_id]

            if not linked_posts:
                continue

            texts = [p.cleaned_text or "" for p in linked_posts]

            try:
                results = classify_texts_for_entity(
                    classifier=classifier,
                    texts=texts,
                    canonical_name=entity.canonical_name,
                    aliases=entity.aliases or (),
                    context_mode=effective_mode,
                    template_lang=effective_lang,
                )
            except Exception as e:
                # Catch per-item inference failures without crashing the batch
                logger.error("Inference failed for event %d: %s", ee.event_id, e)
                continue

            for post, outlet, res in select_representative_outlet_impacts(linked_posts, results):
                impact = EventEntityImpact(
                    event_id=ee.event_id,
                    entity_id=ee.entity_id,
                    source_id=post.source_id,
                    post_id=getattr(post, "post_id", None),
                    outlet=outlet,
                    impact_label=res["impact_label"],
                    confidence=float(res["confidence"]),
                    sentiment_score=float(res["sentiment_score"]),
                    evidence_sentence=res["evidence_sentence"],
                    context_mode=effective_mode,
                )
                session.add(impact)
                total_impacts += 1

            if idx % 5 == 0 or idx == len(pairs):
                session.commit()
                logger.info("Processed %d/%d pairs (%d impacts recorded)...", idx, len(pairs), total_impacts)

        session.commit()
        logger.info("Successfully saved %d impact classification rows.", total_impacts)

    except SQLAlchemyError as exc:
        session.rollback()
        logger.error("Database error during impact classification: %s", exc)
    finally:
        session.close()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run zero-shot NLI entity impact classification.")
    parser.add_argument(
        "--context-mode",
        choices=VALID_CONTEXT_MODES,
        default=None,
        help="Context conditioning mode: full (baseline), target_sentence, or window.",
    )
    parser.add_argument(
        "--template-lang",
        choices=("hi", "en"),
        default=None,
        help="Hypothesis template language: hi or en.",
    )
    args = parser.parse_args()
    process_batch(context_mode=args.context_mode, template_lang=args.template_lang)


if __name__ == "__main__":
    main()
