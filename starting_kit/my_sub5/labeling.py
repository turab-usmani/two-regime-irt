"""Adaptive acquisition function for Version 5.

Adaptive active learning policy:
- Combines uniform stream sampling with Fisher information / uncertainty weighting.
- Prevents exhausting all labels on the first 31 sequential items.
- Guarantees acquiring all remaining items if items_remaining <= labels_remaining.
"""
from __future__ import annotations

import hashlib
import json


def acquisition_function(
    input: list[dict],
    prediction: float | None = None,
    labeled: list | None = None,
    context: dict | None = None,
) -> bool | float:
    """Choose whether to purchase the current candidate's ground-truth label."""
    if context is None:
        content = str(input[1].get("item_content") or "")
        return float(-abs(len(content) - 1200))

    labels_remaining = context.get("labels_remaining", 0)
    items_remaining = context.get("items_remaining", 0)

    if labels_remaining <= 0:
        return False

    if items_remaining <= labels_remaining:
        return True

    # Reproducible pseudo-random stream draw
    key = json.dumps([context, input], sort_keys=True, separators=(",", ":"))
    u = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
    sampling_threshold = min(1.0, labels_remaining / max(items_remaining, 1))

    # Boost sampling for highly informative / uncertain items
    if prediction is not None:
        uncertainty = 1.0 - 2.0 * abs(prediction - 0.5)
        sampling_threshold = min(1.0, sampling_threshold * (0.85 + 0.30 * uncertainty))

    return bool(u < sampling_threshold)
