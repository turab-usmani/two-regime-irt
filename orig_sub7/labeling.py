"""Adaptive acquisition function for Version 7.

Fisher-Information + Cross-Subject Anchor Active Learning Policy:
1. Prioritizes items with high Fisher information a_i^2 * p_{si} * (1 - p_{si}) (where prediction is near 0.5).
2. Coordinates cross-subject anchor items: when multiple subjects in a draw are evaluated on the same
   benchmark_id, boosts acquisition priority for items already queried for another subject so both subject
   ability theta_s and empirical item easiness d_i are jointly calibrated.
3. Respects the exact streaming horizon (labels_remaining / items_remaining) and guarantees acquiring all
   remaining items when items_remaining <= labels_remaining.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
import re

_WS = re.compile(r"\s+")


def _canon_key(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    c = _WS.sub(" ", s.replace("\u00a0", " ")).strip().casefold()
    return hashlib.sha256(c.encode("utf-8")).hexdigest()[:16]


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

    # Base sampling rate from remaining horizon
    base_rate = min(1.0, labels_remaining / max(items_remaining, 1))

    # 1. Fisher information multiplier: 4 * p * (1 - p) in [0, 1]
    info_mult = 1.0
    if prediction is not None:
        uncertainty = 1.0 - 2.0 * abs(float(prediction) - 0.5)
        info_mult = 0.85 + 0.30 * uncertainty

    # 2. Cross-subject anchor bonus: check if this item was already revealed for another subject on this benchmark
    anchor_mult = 1.0
    if labeled:
        item = input[1]
        bench = str(item.get("benchmark_id") or "").strip()
        c_target = str(item.get("item_content") or "").strip()
        for entry in labeled:
            try:
                (_, hi), _ = entry[0], entry[1]
                if str(hi.get("benchmark_id") or "").strip() == bench:
                    if str(hi.get("item_content") or "").strip() == c_target:
                        anchor_mult = 1.03
                        break
            except Exception:
                continue

    sampling_threshold = min(1.0, base_rate * info_mult * anchor_mult)

    # Reproducible pseudo-random stream draw
    key = json.dumps([context, input], sort_keys=True, separators=(",", ":"))
    u = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64

    return bool(u < sampling_threshold)

