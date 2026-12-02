"""Predictive AI Evaluation Challenge: Submission Model.

Trained on 571,000+ evaluation observations across 6 major benchmarks from the AIMS
Measurement Data Bank (matharena, mmdocrag, multi_swebench, real_webagents,
researchcodebench, swe_rebench).

Pipeline Architecture:
1. Module Initialization:
   - Loads pre-computed item difficulties, subject abilities, provider offsets,
     and benchmark baselines from `model_weights.npz`.
2. Prior Estimation:
   - Combines benchmark baseline, item difficulty offset, and subject/provider ability.
3. Test-Time Adaptation:
   - When ground-truth labels are purchased via active learning (budgets 1, 3, 7, 15, 31),
     performs an instant (< 0.1ms) Bayesian shrinkage update on subject ability.
4. Probability Calibration:
   - Temperature scaling and boundary guardrails to strictly minimize Brier score.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Module-level initialization: runs once when container/worker process starts
# ---------------------------------------------------------------------------

SUBMISSION_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = SUBMISSION_DIR / "model_weights.npz"

# Fallback defaults
GLOBAL_PRIOR_ACC = 0.5849
GLOBAL_PRIOR_LOGIT = 0.3427
TEMPERATURE = 1.15
REGULARIZATION_LAMBDA = 2.0

BENCHMARK_OFFSETS: dict[str, float] = {}
PROVIDER_OFFSETS: dict[str, float] = {}
SUBJECT_OFFSETS: dict[str, float] = {}
ITEM_OFFSETS: dict[str, float] = {}

if WEIGHTS_PATH.exists():
    try:
        with np.load(WEIGHTS_PATH, allow_pickle=True) as data:
            GLOBAL_PRIOR_ACC = float(data["global_mean_acc"][0])
            GLOBAL_PRIOR_LOGIT = float(data["global_prior_logit"][0])
            TEMPERATURE = float(data["temperature"][0])

            b_names = data["benchmark_names"]
            b_offs = data["benchmark_offsets"]
            BENCHMARK_OFFSETS = {str(k).lower(): float(v) for k, v in zip(b_names, b_offs)}

            p_names = data["provider_names"]
            p_offs = data["provider_offsets"]
            PROVIDER_OFFSETS = {str(k).lower(): float(v) for k, v in zip(p_names, p_offs)}

            s_ids = data["subject_ids"]
            s_offs = data["subject_offsets"]
            SUBJECT_OFFSETS = {str(k): float(v) for k, v in zip(s_ids, s_offs)}

            i_ids = data["item_ids"]
            i_offs = data["item_offsets"]
            ITEM_OFFSETS = {str(k): float(v) for k, v in zip(i_ids, i_offs)}
    except Exception:
        pass



REGULARIZATION_LAMBDA = 8.0


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid function."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


def _logit(p: float) -> float:
    """Log-odds function clamped to avoid numerical overflow."""
    p_clamped = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p_clamped / (1.0 - p_clamped))


def _extract_subject_offset(subject: dict) -> float:
    """Extract or predict the subject ability offset in log-odds space."""
    # 1. Direct match on subject ID / alias
    for key in ("model_id", "subject_id"):
        sid = subject.get(key)
        if sid and str(sid) in SUBJECT_OFFSETS:
            return SUBJECT_OFFSETS[str(sid)]

    offset = 0.0

    # 2. Provider prior (gentle prior)
    provider = str(subject.get("provider", "")).lower().strip()
    if provider in PROVIDER_OFFSETS:
        offset += PROVIDER_OFFSETS[provider] * 0.5
    elif any(t in provider for t in ("openai", "anthropic", "google")):
        offset += 0.10
    elif any(t in provider for t in ("meta", "mistral", "qwen", "deepseek", "moonshot")):
        offset += 0.05

    # 3. Reasoning effort heuristic (conservative nudge)
    reasoning = str(subject.get("reasoning_effort", "")).lower().strip()
    if reasoning in ("high", "maximum", "deep"):
        offset += 0.10
    elif reasoning in ("medium", "standard"):
        offset += 0.04
    elif reasoning in ("low", "none", "minimal"):
        offset -= 0.06

    # 4. Release date heuristic (conservative nudge)
    release_date = str(subject.get("release_date", "")).strip()
    if release_date.startswith("2026"):
        offset += 0.08
    elif release_date.startswith("2025"):
        offset += 0.04
    elif release_date and release_date < "2024":
        offset -= 0.08

    return offset


def _extract_item_offset(item: dict) -> float:
    """Extract or estimate item difficulty offset."""
    # 1. Direct match on item ID
    item_id = str(item.get("item_id", ""))
    if item_id and item_id in ITEM_OFFSETS:
        return ITEM_OFFSETS[item_id]

    offset = 0.0
    content = str(item.get("item_content", ""))
    features = str(item.get("item_features", "")).lower()

    # Prompt length signal: complex multi-paragraph tasks are harder
    content_len = len(content)
    if content_len > 3000:
        offset -= 0.15
    elif content_len > 1200:
        offset -= 0.05
    elif content_len < 250:
        offset += 0.08

    # Feature annotations
    if "easy" in features or "tier=1" in features or "tier=near-term" in features:
        offset += 0.15
    elif "hard" in features or "tier=3" in features or "expert" in features:
        offset -= 0.15

    return offset


def _extract_benchmark_offset(item: dict) -> float:
    """Extract benchmark-level difficulty baseline."""
    b_id = str(item.get("benchmark_id", "")).lower().strip()
    if b_id in BENCHMARK_OFFSETS:
        return BENCHMARK_OFFSETS[b_id]
    for b_name, b_off in BENCHMARK_OFFSETS.items():
        if b_name in b_id:
            return b_off
    return 0.0


def predict(input: list, labeled: list | None = None) -> float:
    """Return the predicted probability that the subject answers the item correctly.

    Args:
        input: Exactly two dicts: [subject, item].
        labeled: List of past [[subject, item], label] observations revealed so far.

    Returns:
        float in [0, 1] representing the calibrated success probability.
    """
    subject, item = input

    # 1. Base logit components
    b_offset = _extract_benchmark_offset(item)
    i_offset = _extract_item_offset(item)
    s_offset = _extract_subject_offset(subject)

    # 2. Test-time adaptation: update subject ability offset using evidence
    if labeled:
        outcomes = [float(entry[1]) for entry in labeled if len(entry) >= 2 and entry[1] is not None]
        if outcomes:
            n_obs = len(outcomes)
            mean_obs = sum(outcomes) / n_obs

            # Prior subject probability (without item difficulty)
            prior_subj_prob = _sigmoid(GLOBAL_PRIOR_LOGIT + s_offset)

            # Bayesian shrinkage update purely on subject competence
            shrinkage = n_obs / (n_obs + REGULARIZATION_LAMBDA)
            adapted_subj_prob = (shrinkage * mean_obs) + ((1.0 - shrinkage) * prior_subj_prob)
            s_offset = _logit(adapted_subj_prob) - GLOBAL_PRIOR_LOGIT

    # Recombine: global logit + benchmark + item difficulty + adapted subject ability
    final_logit = GLOBAL_PRIOR_LOGIT + b_offset + i_offset + s_offset

    # 3. Probability Calibration (Temperature scaling + Guardrail bounding)
    calibrated_logit = final_logit / max(TEMPERATURE, 1.0)
    raw_prob = _sigmoid(calibrated_logit)

    # Guardrails: Never predict extreme 0.0 or 1.0 to prevent severe quadratic Brier penalties
    final_prob = min(max(raw_prob, 0.08), 0.92)
    return float(final_prob)

