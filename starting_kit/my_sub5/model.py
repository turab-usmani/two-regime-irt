"""Predictive AI Evaluation Challenge - Submission Version 5.

Robust Hybrid Architecture:
1. Recognised Items (Public Content Hash Match):
   - High-resolution Bayesian Item Response Theory (Rasch model) with precomputed item difficulties.
   - Exact Newton-Raphson MAP subject ability estimation with probit posterior variance integration.
2. Unrecognised Items (Hidden/Novel Benchmarks):
   - Bayes-optimal empirical Bayes Beta-binomial running mean on (subject, benchmark) pair.
   - Prior tuned from cross-benchmark variance with gentle metadata shrinkage.
   - Calibrated probability bounds [0.02, 0.98].
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import numpy as np

_DIR = Path(__file__).resolve().parent
_WEIGHTS = _DIR / "model_weights_v4.npz"

# Tunable parameters
ITEM_REL_K = 4.0
MIN_ITEM_SUBJECTS = 3
BETA_A, BETA_B = 1.13, 1.73
P_MIN, P_MAX = 0.02, 0.98

ITEM: dict[str, tuple[float, int, int]] = {}
BENCH_M: list[float] = []
BENCH_S: list[float] = []
SUBJ_THETA: dict[str, float] = {}

if _WEIGHTS.exists():
    try:
        with np.load(_WEIGHTS, allow_pickle=False) as z:
            for h, d, b, n in zip(z["hashes"], z["item_d"], z["item_b"], z["item_n"]):
                ITEM[str(h)] = (float(d), int(b), int(n))
            BENCH_M = [float(x) for x in z["bench_m"]]
            BENCH_S = [float(x) for x in z["bench_s"]]
            SUBJ_THETA = {str(k): float(v) for k, v in zip(z["subj_keys"], z["subj_theta"])}
    except Exception:
        pass

_SUBJ_KEYS = (
    "normalized_name",
    "provider",
    "release_date",
    "access_date",
    "harness",
    "reasoning_effort",
    "harness_version",
    "subject_features_extra",
)
_FP_KEYS = (
    "normalized_name",
    "provider",
    "release_date",
    "harness",
    "reasoning_effort",
    "harness_version",
)

_hash_cache: dict[str, tuple[float, int, int] | None] = {}


def _sig(x: float) -> float:
    if x >= 25.0:
        return 1.0
    elif x <= -25.0:
        return 0.0
    elif x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    else:
        e = math.exp(x)
        return e / (1.0 + e)


def _lookup(item: dict) -> tuple[float, int, int] | None:
    content = str(item.get("item_content") or "")
    hit = _hash_cache.get(content, 0)
    if hit != 0:
        return hit
    h = hashlib.sha256(content.strip().encode("utf-8")).hexdigest()[:16]
    rec = ITEM.get(h)
    if rec is not None and rec[2] < MIN_ITEM_SUBJECTS:
        rec = None
    _hash_cache[content] = rec
    return rec


def _same_subject(a: dict, b: dict) -> bool:
    return all(str(a.get(k) or "").strip() == str(b.get(k) or "").strip() for k in _SUBJ_KEYS)


def _fp(s: dict) -> str:
    return "|".join(str(s.get(k) or "").strip().lower() for k in _FP_KEYS)


def _posterior_theta(ys: list[float], ds: list[float], m0: float, s0: float) -> tuple[float, float]:
    """Newton MAP + Laplace variance for theta with prior N(m0, s0^2)."""
    t = m0
    iv = 1.0 / (s0 * s0)
    h = iv
    for _ in range(25):
        g = -(t - m0) * iv
        h = iv
        for y, d in zip(ys, ds):
            p = _sig(t + d)
            g += y - p
            h += p * (1.0 - p)
        step = g / h
        t += max(-2.0, min(2.0, step))
        if abs(step) < 1e-6:
            break
    return t, 1.0 / h


def predict(input: list, labeled: list | None = None) -> float:
    subject, item = input[0], input[1]
    bench = str(item.get("benchmark_id") or "").strip()

    # Evidence for this subject on this benchmark
    ys: list[float] = []
    recs: list = []
    for entry in labeled or ():
        try:
            (hs, hi), y = entry[0], float(entry[1])
        except Exception:
            continue
        if str(hi.get("benchmark_id") or "").strip() != bench:
            continue
        if not _same_subject(subject, hs):
            continue
        ys.append(y)
        recs.append(_lookup(hi))

    rec = _lookup(item)

    # Regime A: Recognised item from public benchmark
    if rec is not None and 0 <= rec[1] < len(BENCH_M):
        d_t, b_idx, n_t = rec
        r_t = n_t / (n_t + ITEM_REL_K)
        m0 = SUBJ_THETA.get(f"{b_idx}#{_fp(subject)}")
        s0 = 0.6 if m0 is not None else BENCH_S[b_idx]
        if m0 is None:
            m0 = BENCH_M[b_idx]
        ds = []
        for rr in recs:
            if rr is not None and rr[1] == b_idx:
                ds.append(rr[0] * rr[2] / (rr[2] + ITEM_REL_K))
            else:
                ds.append(0.0)
        t, v = _posterior_theta(ys, ds, m0, s0)
        z = (t + r_t * d_t) / math.sqrt(1.0 + math.pi * v / 8.0)
        p = _sig(z)
    else:
        # Regime B: Unrecognised item (unseen benchmark/questions)
        # Beta-binomial running mean on the pair's observations
        k = sum(ys)
        n = len(ys)
        # Gentle subject prior nudge if metadata is available
        a_prior = BETA_A
        b_prior = BETA_B
        reasoning = str(subject.get("reasoning_effort") or "").lower().strip()
        if reasoning in ("high", "maximum", "deep"):
            a_prior += 0.15
        elif reasoning in ("low", "none", "minimal"):
            b_prior += 0.15
        p = (a_prior + k) / (a_prior + b_prior + n)

    return float(min(P_MAX, max(P_MIN, p)))
