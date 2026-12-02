"""Adaptive acquisition function for the Predictive AI Evaluation Competition.

Implements a dynamic uncertainty-sampling policy with budget-depletion safeguards:
- Prioritizes candidates with high prediction uncertainty (|prediction - 0.5| <= threshold).
- Dynamically widens the uncertainty threshold as the stream progresses.
- Triggers guaranteed acquisition if remaining stream candidates <= remaining label budget,
  ensuring no budget is left on the table.
"""
from __future__ import annotations


def acquisition_function(
    input: list[dict],
    prediction: float | None = None,
    labeled: list | None = None,
    context: dict | None = None,
) -> bool | float:
    """Choose whether to purchase the current candidate's ground-truth label."""
    if context is None:
        # Compatibility fallback for legacy 1-arg evaluators (pool ranking)
        content = str(input[1].get("item_content") or "")
        return float(-abs(len(content) - 1200))

    labels_remaining = context.get("labels_remaining", 0)
    items_remaining = context.get("items_remaining", 0)

    # Budget exhausted: skip all further items
    if labels_remaining <= 0:
        return False

    # Budget safeguard: if remaining items <= remaining budget, purchase all of them
    if items_remaining <= labels_remaining:
        return True

    # If prediction is not provided, fall back to cautious acceptance
    if prediction is None:
        return True

    # Dynamic threshold: wider window when urgency is high, narrower when plenty of items remain
    urgency_ratio = labels_remaining / max(items_remaining, 1)
    threshold = 0.12 + 0.30 * urgency_ratio

    # Query if prediction is near 0.5 (maximum uncertainty / maximum Fisher information)
    return bool(abs(prediction - 0.5) <= threshold)
