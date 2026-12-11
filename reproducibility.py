"""Shared reproducibility utilities for deterministic seeding and HF model loading."""

import logging
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

DEFAULT_SEED = 42


@dataclass(frozen=True)
class InferenceConfig:
    """Explicit, loggable configuration for an ML inference stage."""

    stage: str
    model_name: str
    revision: Optional[str]
    local_files_only: bool
    seed: int
    device: str


def set_global_seed(seed: Optional[int] = None) -> int:
    """Seed Python, NumPy, and PyTorch (when installed) deterministically."""
    resolved = DEFAULT_SEED if seed is None else int(seed)
    os.environ["PYTHONHASHSEED"] = str(resolved)
    random.seed(resolved)
    np.random.seed(resolved)

    try:
        import torch

        torch.manual_seed(resolved)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(resolved)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    return resolved


def get_configured_seed(explicit_seed: Optional[int] = None) -> int:
    """Return explicit seed or OSINT_SEED env var (default 42)."""
    if explicit_seed is not None:
        return int(explicit_seed)
    raw = os.getenv("OSINT_SEED", str(DEFAULT_SEED)).strip()
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_SEED


def _is_truthy(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes"}


def get_inference_config(
    stage: str,
    model_env: str,
    default_model: str,
    revision_env: str,
    seed: Optional[int] = None,
) -> InferenceConfig:
    """Read pinned model, revision, offline mode, seed, and device from environment."""
    model_name = os.getenv(model_env, default_model).strip() or default_model
    revision = os.getenv(revision_env, "").strip() or None
    local_only = _is_truthy(os.getenv("HF_LOCAL_FILES_ONLY", "false"))
    resolved_seed = get_configured_seed(seed)

    device = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
    except Exception:
        pass

    return InferenceConfig(
        stage=stage,
        model_name=model_name,
        revision=revision,
        local_files_only=local_only,
        seed=resolved_seed,
        device=device,
    )


def build_hf_load_kwargs(cfg: InferenceConfig) -> Dict[str, Any]:
    """Build HuggingFace loader kwargs without breaking older/mocked callers."""
    kwargs: Dict[str, Any] = {}
    if cfg.revision:
        kwargs["revision"] = cfg.revision
    if cfg.local_files_only:
        kwargs["local_files_only"] = True
    return kwargs


def log_inference_config(logger: logging.Logger, cfg: InferenceConfig) -> None:
    """Log full inference provenance for reproducible experiment/batch runs."""
    logger.info(
        "Inference config [%s]: model=%s revision=%s local_only=%s seed=%d device=%s",
        cfg.stage,
        cfg.model_name,
        cfg.revision or "unpinned-default",
        cfg.local_files_only,
        cfg.seed,
        cfg.device,
    )
