# Predictive AI Evaluation Challenge — Submission (`my_submission7`)
# Predictive AI Evaluation Challenge — Submission (`submission`)

## 1. Overview

This repository/archive contains our complete submission (`my_sub7` / `my_submission7.zip`) for the **AIMS Predictive AI Evaluation Challenge**: a **Two-Regime Bayesian Item Response Theory (2PL IRT)** framework with a **Three-Tier Item Recognition Cascade** and **Uncertainty-Weighted Streaming Active Acquisition**.
This repository/archive contains our complete submission (`submission` / `submission.zip`) for the **AIMS Predictive AI Evaluation Challenge**: a **Two-Regime Bayesian Item Response Theory (2PL IRT)** framework with a **Three-Tier Item Recognition Cascade** and **Uncertainty-Weighted Streaming Active Acquisition**.

### Core Components
1. **Three-Tier Item Recognition Cascade (`model.py`)**:
   - **Tier 1 (Exact & Canonical 64-bit SHA-256 Prompt Lookup):** Matches 64-bit little-endian SHA-256 prefixes of raw and NFKC-canonicalized item prompts against $71,988$ pre-calibrated items across $83$ suites from the public Measurement Data Bank (`aims-foundations/measurement-db`), applying empirical Bayes shrinkage $w_i = n_i / (n_i + 3.5)$ on item easiness $d_i$ and discrimination $a_i \in [0.55, 1.85]$.
   - **Tier 2 (64-Permutation Word-Shingle MinHash LSH & Structured Feature Table):** On Tier 1 misses, computes a 64-permutation MinHash signature over word $k$-grams ($k=3$ for $<25$ tokens, $k=5$ for $\ge 25$ tokens) indexed across $16$ LSH bands of $4$ rows ($5,889$ primary signatures, Jaccard threshold $\tau_{\text{fuzzy}} = 0.65$), supplemented by an exact lookup table of $5,000$ structured `item_features` strings.
   - **Tier 3 (2,080-Dimensional Explanatory IRT / LLTM Ridge Regressor):** For unseen cold-start items, predicts item easiness $\hat{d}_i^{\text{LLTM}}$ and discrimination $\hat{a}_i^{\text{LLTM}}$ from 32 dense structural complexity features concatenated with 2,048 signed CRC-32 hashed word and feature $n$-grams.
2. **Two-Regime Online Bayesian Inference (`model.py`)**:
   - **Regime A (Recognized Benchmark Suite):** Initializes subject ability $\theta_s \sim \mathcal{N}(m_0, s_0^2)$ from $1,917$ pre-calibrated subject fingerprints (or a 17-feature subject metadata ridge regression fallback for unseen subjects) with a progressive prior standard deviation ($s_0 \le 1.05$ for $n_{\text{own}} \le 1$, $\le 1.35$ for $n_{\text{own}} > 1$). Online MAP ability $\hat{\theta}_s^{(k)}$ and Laplace posterior variance $v_\theta^{(k)}$ are computed via damped Newton-Raphson updates and marginalized analytically via the MacKay probit-normal convolution approximation, optionally blended with consistency-verified empirical responses (`RESP_H64`, $167,554$ entries).
   - **Regime B (Unseen Cold-Start Benchmark Suite):** Computes a damped Beta-binomial baseline pass rate $\hat{p}_{\text{anchor}}^{(k)}$ with progressive pseudo-counts $n_0(n_{\text{own}}) \in \{4.60, 3.80, 3.10\}$ for $n_{\text{own}} \le 1$, $\le 3$, and $>3$, combined in log-odds space with relative Tier 3 LLTM item easiness offsets and cross-subject anchor observations.
3. **Uncertainty-Weighted Streaming Active Acquisition (`labeling.py`)**:
   - Prioritizes candidate items with high Bernoulli Fisher variance $4\hat{p}_{s,i}(1 - \hat{p}_{s,i})$ and cross-subject anchor overlap ($1.08\times$ boost) while respecting the exact streaming horizon $B_{\text{rem}} / N_{\text{rem}}$ across cumulative label budgets $\mathcal{K} = \{0, 1, 3, 7, 15, 31\}$.

---

## 2. Archive Structure

When extracted, `my_submission7.zip` (and the `my_sub7/` directory) contains the following files at the root:
When extracted, `submission.zip` (and the `submission/` directory) contains the following files at the root:

```text
my_sub7/
submission/
├── README.md                # Reproduction instructions and complete source code listing
├── model.py                 # Online Two-Regime Bayesian 2PL IRT + Three-Tier Recognition predictor
├── labeling.py              # Uncertainty-weighted + cross-subject anchor active acquisition policy
├── model_weights_v7.npz     # Pre-calibrated 83-suite 2PL IRT, MinHash LSH, LLTM & Subject Ridge weights (3.66 MB)
└── prediction_config.json   # Worker concurrency configuration ({"concurrency": 4})
```

> **Zero External Runtime Dependencies:** At inference time (`model.py` and `labeling.py`), the submission uses **only** the Python standard library (`hashlib`, `json`, `math`, `re`, `unicodedata`, `zlib`, `pathlib`) and `numpy`. No network calls, external APIs, or GPU resources are required.

---

## 3. Step-by-Step Instructions to Reproduce

### Step 0: Environment Setup
Ensure Python $\ge 3.10$ is installed and install the standard starting-kit packages:

```bash
pip install numpy pandas pyarrow scipy huggingface_hub python-dotenv
```

If downloading the full public Measurement Data Bank from HuggingFace (`aims-foundations/measurement-db`), set your HuggingFace read token in `.env` at the repository root (or export it in your shell):

```bash
export HF_TOKEN="hf_your_token_here"
```

### Step 1: Download the Local Starting-Kit Data & Public Measurement Data Bank
From the `starting_kit/` root directory, download the 6 local development benchmark suites (`matharena`, `mmdocrag`, `multi_swebench`, `real_webagents`, `researchcodebench`, `swe_rebench`):

```bash
python download_data.py
```

### Step 2: Reproduce Offline Pre-Calibration (`model_weights_v7.npz`) and Package `my_submission7.zip`
To re-run the complete offline training pipeline from scratch (which downloads the candidate benchmark tables from `aims-foundations/measurement-db`, fits the regularized 2PL IRT parameters across 83 suites, builds the 64-permutation MinHash LSH index, fits the 17-feature Subject Metadata Ridge prior and 2,080-feature LLTM Ridge regressor, saves `my_sub7/model_weights_v7.npz`, and packages `my_submission7.zip`), run:
### Step 2: Reproduce Offline Pre-Calibration (`model_weights_v7.npz`) and Package `submission.zip`
To re-run the complete offline training pipeline from scratch (which downloads the candidate benchmark tables from `aims-foundations/measurement-db`, fits the regularized 2PL IRT parameters across 83 suites, builds the 64-permutation MinHash LSH index, fits the 17-feature Subject Metadata Ridge prior and 2,080-feature LLTM Ridge regressor, saves `model_weights_v7.npz`, and packages `submission.zip`), run:

```bash
python analysis/build_v8_all.py
```

*(Alternatively, to package and validate `my_submission7.zip` directly from the existing `my_sub7/` directory, run `python analysis/package_v7.py`.)*
*(Alternatively, to package and validate `submission.zip` directly from the submission directory, run `python analysis/package_v7.py`.)*

### Step 3: Validate the Submission ZIP and Run the Official Smoke Tests
Verify that `my_submission7.zip` passes all static and runtime checks in the official competition validator and local ingestion smoke test:
Verify that `submission.zip` passes all static and runtime checks in the official competition validator and local ingestion smoke test:

```bash
python tools/check_submission_zip.py my_submission7.zip
python tools/run_smoke_test.py my_sub7 --concurrency 4
python tools/run_smoke_test.py my_sub7 --concurrency 1
python tools/check_submission_zip.py submission.zip
python tools/run_smoke_test.py submission --concurrency 4
python tools/run_smoke_test.py submission --concurrency 1
```

### Step 4: Reproduce Multi-Scenario Evaluations & Murphy Brier Decomposition
To reproduce all local multi-scenario evaluation numbers (`LOSO`, `PERTURBED`, `UNSEEN_ITEMS`, `LOBO`, and `IN_POOL`), 10,000-resample bootstrap confidence intervals, and the 6-checkpoint Murphy (1973) Brier decompositions reported in the paper:

```bash
python analysis/verify_paper_metrics.py
```

This script writes the full JSON verification outputs to `analysis/verified_metrics.json` and `analysis/artifact_inspection.json`.

---

## 4. Complete Submission Source Code

For self-contained inspection on OpenReview, the complete verbatim source code of every file in our submission (`prediction_config.json`, `labeling.py`, `model.py`) as well as the offline training and packaging script (`analysis/build_v8_all.py`) is provided below.

### 4.1 `prediction_config.json`

```json
{"concurrency": 4}
```

---

### 4.2 `labeling.py` (Active Acquisition Policy)

```python
"""Adaptive acquisition function for Version 8.

Fisher-Information + Cross-Subject Anchor Active Learning Policy:
1. Prioritizes items with high Fisher information p_{si} * (1 - p_{si}) (where prediction is near 0.5),
   maximizing expected posterior variance reduction per acquired label.
2. Coordinates cross-subject anchor items: when multiple subjects in a draw are evaluated on the same
   benchmark_id, boosts acquisition priority for items already queried for another subject so both subject
   ability theta_s and empirical item easiness d_i are jointly calibrated.
3. Respects the exact streaming horizon (labels_remaining / items_remaining) and guarantees acquiring all
   remaining items when items_remaining <= labels_remaining.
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

    # Base sampling rate from remaining horizon
    base_rate = min(1.0, labels_remaining / max(items_remaining, 1))

    # 1. Fisher information multiplier: 4 * p * (1 - p) in [0, 1]
    info_mult = 1.0
    if prediction is not None:
        p = max(0.01, min(0.99, float(prediction)))
        fisher = 4.0 * p * (1.0 - p)  # peaks at 1.0 when p = 0.5
        info_mult = 0.82 + 0.36 * fisher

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
                        anchor_mult = 1.08
                        break
            except Exception:
                continue

    sampling_threshold = min(1.0, base_rate * info_mult * anchor_mult)

    # Reproducible pseudo-random stream draw
    key = json.dumps([context, input], sort_keys=True, separators=(",", ":"))
    u = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64

    return bool(u < sampling_threshold)
```

---

### 4.3 `model.py` (Two-Regime Bayesian 2PL IRT + Three-Tier Recognition Predictor)

```python
"""Predictive AI Evaluation Challenge - Submission Version 8.

Unified Multi-Benchmark 2PL IRT + Empirical Response Lookup + Damped Online Calibration:
1. Tier 1 (Exact & Canonical Content Hash Lookup across Measurement-DB Benchmarks):
   - 64-bit SHA-256 exact and NFKC-canonicalised item lookup into aligned 2PL parameters (d_i, a_i, b_idx, n_subj).
   - Direct empirical (subject, item) response lookup (RESP_H64) with Bayesian consistency verification against
     revealed in-stream labels.
2. Tier 2 (Fuzzy MinHash/LSH Shingle + Exact Structured item_features Match):
   - 64-permutation MinHash with 16x4 LSH banding over word shingles plus empirical difficulty lookup on
     exact benchmark `item_features` strings.
3. Tier 3 (Explanatory IRT / LLTM for Cold-Start Unseen Items):
   - Predicts item easiness d_hat_i and discrimination a_hat_i from prompt complexity covariates and hashed
     word/feature n-grams without ever false-triggering Regime A on unseen benchmarks.
4. Progressive-Variance 2PL Online Updater:
   - Protects small-budget steps (n = 1, 3) with tighter prior precision so a single noisy label cannot
     cause a Brier spike, while relaxing prior variance for n >= 7 to converge rapidly to asymptotic ability.
"""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
import zlib
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent
_WEIGHTS = _DIR / "model_weights_v7.npz"

P_MIN, P_MAX = 0.015, 0.985
ITEM_REL_K = 3.5
MIN_ITEM_SUBJECTS = 2

NPERM, BANDS, ROWS = 64, 16, 4
FUZZY_THRESHOLD = 0.65
_MERSENNE = (1 << 31) - 1
_rs = np.random.RandomState(20261027)
_A = _rs.randint(1, _MERSENNE, size=NPERM).astype(np.uint64)
_B = _rs.randint(0, _MERSENNE, size=NPERM).astype(np.uint64)
_WS = re.compile(r"\s+")
_TOK = re.compile(r"\w+", re.UNICODE)
HASH_DIM = 2048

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

# Lookup structures populated from model_weights_v7.npz
ITEM_EXACT: dict[int, tuple[float, float, int, int]] = {}
ITEM_CANON: dict[int, tuple[float, float, int, int]] = {}
FEAT_TABLE: dict[str, tuple[float, int, int]] = {}

RESP_H64: np.ndarray = np.empty(0, dtype=np.uint64)
RESP_VAL: np.ndarray = np.empty(0, dtype=np.uint8)

FUZZY_SIGS: np.ndarray | None = None
FUZZY_D: np.ndarray | None = None
FUZZY_A: np.ndarray | None = None
FUZZY_B: np.ndarray | None = None
FUZZY_N: np.ndarray | None = None
LSH_BUCKETS: list[dict[bytes, list[int]]] = [dict() for _ in range(BANDS)]

BENCH_M: list[float] = []
BENCH_S: list[float] = []
SUBJ_THETA: dict[str, float] = {}
W_SUBJ: np.ndarray | None = None
W_LLTM_D: np.ndarray | None = None
W_LLTM_A: np.ndarray | None = None
W_DOM: np.ndarray | None = None

# Optional masks for ablation / harness testing
DISABLE_EXACT_LOOKUP = False
DISABLE_FUZZY_LOOKUP = False
DISABLE_LLTM = False
DISABLE_RESP_LOOKUP = False
STRICT_LOBO = False


def _h64_str(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "little")


def _exact_h64(text: str) -> int:
    return _h64_str(text.strip())


def _canon(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    return _WS.sub(" ", s.replace("\u00a0", " ")).strip().casefold()


def _canon_h64(text: str) -> int:
    return _h64_str(_canon(text))


def _load_weights(path: Path) -> None:
    global FUZZY_SIGS, FUZZY_D, FUZZY_A, FUZZY_B, FUZZY_N, BENCH_M, BENCH_S
    global W_SUBJ, W_LLTM_D, W_LLTM_A, W_DOM, LSH_BUCKETS, RESP_H64, RESP_VAL
    if not path.exists():
        return
    try:
        with np.load(path, allow_pickle=False) as z:
            ITEM_EXACT.clear()
            ITEM_CANON.clear()
            ex_h = z["ex_h64"]
            cn_h = z["cn_h64"]
            item_d = z["item_d"]
            item_a = z["item_a"]
            item_b = z["item_b"]
            item_n = z["item_n"]
            for ek, ck, d, a, b, n in zip(
                ex_h.tolist(), cn_h.tolist(), item_d.tolist(), item_a.tolist(), item_b.tolist(), item_n.tolist()
            ):
                rec = (float(d), float(a), int(b), int(n))
                if ek not in ITEM_EXACT or rec[3] > ITEM_EXACT[ek][3]:
                    ITEM_EXACT[ek] = rec
                if ck not in ITEM_CANON or rec[3] > ITEM_CANON[ck][3]:
                    ITEM_CANON[ck] = rec

            FEAT_TABLE.clear()
            if "feat_keys" in z:
                for fk, fd, fb, fn in zip(
                    z["feat_keys"].tolist(), z["feat_d"].tolist(), z["feat_b"].tolist(), z["feat_n"].tolist()
                ):
                    FEAT_TABLE[str(fk)] = (float(fd), int(fb), int(fn))

            if "resp_h64" in z and "resp_val" in z:
                RESP_H64 = z["resp_h64"]
                RESP_VAL = z["resp_val"]

            if "fuzzy_sigs" in z and len(z["fuzzy_sigs"]) > 0:
                FUZZY_SIGS = z["fuzzy_sigs"]
                FUZZY_D = z["fuzzy_d"]
                FUZZY_A = z["fuzzy_a"]
                FUZZY_B = z["fuzzy_b"]
                FUZZY_N = z["fuzzy_n"]
                LSH_BUCKETS = [dict() for _ in range(BANDS)]
                for idx in range(len(FUZZY_SIGS)):
                    row = FUZZY_SIGS[idx]
                    for b_band in range(BANDS):
                        key_b = row[b_band * ROWS : (b_band + 1) * ROWS].tobytes()
                        LSH_BUCKETS[b_band].setdefault(key_b, []).append(idx)

            BENCH_M = [float(x) for x in z["bench_m"].tolist()]
            BENCH_S = [float(x) for x in z["bench_s"].tolist()]
            SUBJ_THETA.clear()
            for k, v in zip(z["subj_keys"].tolist(), z["subj_theta"].tolist()):
                SUBJ_THETA[str(k)] = float(v)

            W_SUBJ = z["w_subj"].astype(np.float32)
            W_LLTM_D = z["w_lltm_d"].astype(np.float32)
            W_LLTM_A = z["w_lltm_a"].astype(np.float32)
            W_DOM = z["W_dom"].astype(np.float32)
    except Exception:
        pass


_load_weights(_WEIGHTS)

_item_cache: dict[tuple[str, str], tuple[int, float, float, int, float, bool]] = {}


def _sig(x: float) -> float:
    if x >= 25.0:
        return 1.0
    if x <= -25.0:
        return 0.0
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _lookup_resp(subj_key: str, item_ck: int) -> float | None:
    if DISABLE_RESP_LOOKUP or len(RESP_H64) == 0:
        return None
    h = _h64_str(f"{subj_key}#{item_ck}")
    idx = int(np.searchsorted(RESP_H64, np.uint64(h)))
    if idx < len(RESP_H64) and int(RESP_H64[idx]) == h:
        return float(RESP_VAL[idx]) / 200.0
    return None


def _shingle_set(text: str) -> set[int]:
    toks = _TOK.findall(_canon(text))
    if len(toks) < 3:
        return set()
    k = 3 if len(toks) < 25 else 5
    return {zlib.crc32(" ".join(toks[i : i + k]).encode("utf-8")) for i in range(len(toks) - k + 1)}


def _minhash(shingles: set[int]) -> np.ndarray | None:
    if not shingles:
        return None
    arr = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))
    return ((arr[None, :] * _A[:, None] + _B[:, None]) % np.uint64(_MERSENNE)).min(axis=1).astype(np.uint32)


def _extract_item_vec(c_str: str, f_str: str) -> np.ndarray:
    c_low = c_str.lower()
    f_low = f_str.lower()

    n_chars = len(c_str)
    lines = c_str.split("\n")
    n_lines = len(lines)
    words = _TOK.findall(c_low)
    n_words = len(words)
    uniq_words = len(set(words))

    log_chars = math.log1p(n_chars)
    log_lines = math.log1p(n_lines)
    log_words = math.log1p(n_words)
    ttr = uniq_words / max(n_words, 1)
    avg_wlen = sum(len(w) for w in words) / max(n_words, 1)

    n_dollar = c_str.count("$")
    n_backslash = c_str.count("\\")
    n_braces = c_str.count("{") + c_str.count("}")
    n_brackets = c_str.count("[") + c_str.count("]")
    n_parens = c_str.count("(") + c_str.count(")")
    n_backticks = c_str.count("`")
    n_digits = sum(ch.isdigit() for ch in c_str)
    n_upper = sum(ch.isupper() for ch in c_str)

    has_def_class = 1.0 if ("def " in c_low or "class " in c_low or "import " in c_low) else 0.0
    has_diff = 1.0 if ("diff --git" in c_low or "@@" in c_str or "traceback" in c_low) else 0.0
    has_math = 1.0 if ("\\frac" in c_str or "\\sum" in c_str or "\\int" in c_str or "prove" in c_low) else 0.0
    has_url = 1.0 if ("http://" in c_low or "https://" in c_low or "website=" in f_low) else 0.0

    has_feats = 1.0 if (f_low not in ("", "none", "nan", "null")) else 0.0
    is_comp = 1.0 if "competition=" in f_low else 0.0
    is_lang = 1.0 if "lang=" in f_low else 0.0
    is_web = 1.0 if "website=" in f_low else 0.0
    is_paper = 1.0 if "paper=" in f_low else 0.0

    prob_idx = 0.0
    has_prob_idx = 0.0
    m_idx = re.search(r"problem_idx=(\d+)", f_low)
    if m_idx:
        has_prob_idx = 1.0
        prob_idx = math.log1p(float(m_idx.group(1)))

    is_aime = 1.0 if "aime" in f_low else 0.0
    is_hmmt = 1.0 if ("hmmt" in f_low or "putnam" in f_low or "usamo" in f_low or "imo" in f_low) else 0.0
    is_amc = 1.0 if ("amc" in f_low or "smt" in f_low or "brumo" in f_low) else 0.0

    lang_py = 1.0 if "lang=python" in f_low else 0.0
    lang_cpp_rs = 1.0 if ("lang=cpp" in f_low or "lang=c++" in f_low or "lang=rust" in f_low) else 0.0
    lang_js_ts = 1.0 if ("lang=js" in f_low or "lang=ts" in f_low or "lang=javascript" in f_low or "lang=typescript" in f_low) else 0.0
    lang_java_go = 1.0 if ("lang=java" in f_low or "lang=go" in f_low) else 0.0

    dense = np.array([
        1.0,
        log_chars / 10.0,
        log_lines / 6.0,
        log_words / 8.0,
        ttr,
        avg_wlen / 10.0,
        math.log1p(n_dollar) / 5.0,
        math.log1p(n_backslash) / 5.0,
        math.log1p(n_braces) / 5.0,
        math.log1p(n_brackets) / 5.0,
        math.log1p(n_parens) / 5.0,
        math.log1p(n_backticks) / 5.0,
        n_digits / max(n_chars, 1),
        n_upper / max(n_chars, 1),
        has_def_class,
        has_diff,
        has_math,
        has_url,
        has_feats,
        is_comp,
        is_lang,
        is_web,
        is_paper,
        has_prob_idx,
        prob_idx / 3.0,
        is_aime,
        is_hmmt,
        is_amc,
        lang_py,
        lang_cpp_rs,
        lang_js_ts,
        lang_java_go,
    ], dtype=np.float32)

    hashed = np.zeros(HASH_DIM, dtype=np.float32)
    w_sub = (words[:200] + words[-200:]) if len(words) > 400 else words
    for w in w_sub:
        h = zlib.crc32(w.encode("utf-8"))
        hashed[h % HASH_DIM] += 1.0 if (h & (1 << 31)) else -1.0

    for i in range(len(w_sub) - 1):
        bg = w_sub[i] + "_" + w_sub[i + 1]
        h = zlib.crc32(bg.encode("utf-8"))
        hashed[h % HASH_DIM] += 0.7 * (1.0 if (h & (1 << 31)) else -1.0)

    if f_low and has_feats:
        for kv in f_low.split(";"):
            kv = kv.strip()
            if not kv:
                continue
            h = zlib.crc32(("FEAT_" + kv).encode("utf-8"))
            hashed[h % HASH_DIM] += 2.5 * (1.0 if (h & (1 << 31)) else -1.0)
            if "=" in kv:
                k_part = kv.split("=", 1)[0].strip()
                hk = zlib.crc32(("KEY_" + k_part).encode("utf-8"))
                hashed[hk % HASH_DIM] += 1.5 * (1.0 if (hk & (1 << 31)) else -1.0)

    norm = float(np.linalg.norm(hashed))
    if norm > 0:
        hashed /= norm

    return np.concatenate([dense, hashed])


def _extract_subject_vec(subj: dict) -> np.ndarray:
    name = str(subj.get("normalized_name") or "").lower().strip()
    prov = str(subj.get("provider") or "").lower().strip()
    rel = str(subj.get("release_date") or "").strip()
    har = str(subj.get("harness") or "").lower().strip()
    reas = str(subj.get("reasoning_effort") or "").lower().strip()

    has_meta = 1.0 if (name or prov or rel or har or reas) else 0.0
    rel_year = 0.0
    has_rel = 0.0
    m = re.match(r"(\d{4})-(\d{2})(?:-(\d{2}))?", rel)
    if m:
        has_rel = 1.0
        y = int(m.group(1))
        mo = int(m.group(2))
        dy = int(m.group(3) or 15)
        rel_year = (y + (mo - 1) / 12.0 + dy / 365.0) - 2024.5

    reas_val = 0.0
    if reas in ("high", "xhigh", "maximum", "max", "deep", "extended"):
        reas_val = 1.0
    elif reas in ("medium", "med", "standard", "default"):
        reas_val = 0.3
    elif reas in ("low", "minimal", "none", "off", "false"):
        reas_val = -0.6

    is_o1_o3_r1 = 1.0 if any(k in name for k in ("o1", "o3", "o4", "r1", "qwq", "thinking", "reasoner", "deepseek-r1")) else 0.0
    is_claude_35_37_4 = 1.0 if any(k in name for k in ("claude-3-5", "claude-3.5", "claude-3-7", "claude-3.7", "claude-4", "sonnet-4", "opus-4")) else 0.0
    is_gpt4o_41_5 = 1.0 if any(k in name for k in ("gpt-4o", "gpt-4.1", "gpt-4.5", "gpt-5")) else 0.0
    is_gemini_pro_2 = 1.0 if any(k in name for k in ("gemini-1.5-pro", "gemini-2", "gemini-2.5", "gemini-exp")) else 0.0
    is_mini_flash_haiku = 1.0 if any(k in name for k in ("mini", "flash", "haiku", "nano", "lite", "small", "7b", "8b", "3b", "1.5b")) else 0.0
    is_large_open = 1.0 if any(k in name for k in ("70b", "72b", "405b", "671b", "v3", "qwen2.5", "qwen3", "llama-3.1", "llama-3.3")) else 0.0

    p_openai = 1.0 if "openai" in prov or "openai" in name else 0.0
    p_anthropic = 1.0 if "anthropic" in prov or "claude" in name else 0.0
    p_google = 1.0 if "google" in prov or "gemini" in name else 0.0
    p_deepseek = 1.0 if "deepseek" in prov or "deepseek" in name else 0.0
    p_qwen = 1.0 if "qwen" in prov or "alibaba" in prov or "qwen" in name else 0.0
    p_meta = 1.0 if "meta" in prov or "llama" in name else 0.0

    return np.array([
        1.0,
        has_meta,
        has_rel,
        rel_year,
        reas_val,
        is_o1_o3_r1,
        is_claude_35_37_4,
        is_gpt4o_41_5,
        is_gemini_pro_2,
        is_mini_flash_haiku,
        is_large_open,
        p_openai,
        p_anthropic,
        p_google,
        p_deepseek,
        p_qwen,
        p_meta,
    ], dtype=np.float32)


def _resolve_item(item: dict) -> tuple[int, float, float, int, float, bool]:
    """Multi-tier item resolution returning:
       (canon_h64, d_eff, a_eff, b_idx, var_d, is_recognized)
    """
    content = str(item.get("item_content") or "")
    feats = str(item.get("item_features") or "").strip()
    cache_key = (content, feats)
    hit = _item_cache.get(cache_key)
    if hit is not None:
        return hit

    ck = _canon_h64(content)

    # Tier 1: Exact or Canonical 64-bit SHA-256 Lookup
    if not DISABLE_EXACT_LOOKUP:
        ek = _exact_h64(content)
        rec = ITEM_EXACT.get(ek) or ITEM_CANON.get(ck)
        if rec is not None and rec[3] >= MIN_ITEM_SUBJECTS:
            d_raw, a_raw, b_idx, n_subj = rec
            rel = n_subj / (n_subj + ITEM_REL_K)
            d_eff = rel * d_raw
            a_eff = 1.0 + 0.35 * rel * (a_raw - 1.0)
            var_d = 0.25 / (n_subj + 3.0)
            res = (ck, float(d_eff), float(a_eff), int(b_idx), float(var_d), True)
            if len(_item_cache) < 120000:
                _item_cache[cache_key] = res
            return res

    # Tier 2: High-Confidence Fuzzy MinHash/LSH Shingle Lookup
    if not DISABLE_FUZZY_LOOKUP and FUZZY_SIGS is not None and len(FUZZY_SIGS) > 0:
        sh = _shingle_set(content)
        if sh:
            sig = _minhash(sh)
            if sig is not None:
                cands: set[int] = set()
                for b_band in range(BANDS):
                    key_b = sig[b_band * ROWS : (b_band + 1) * ROWS].tobytes()
                    cands.update(LSH_BUCKETS[b_band].get(key_b, ()))
                if cands:
                    idx_arr = np.fromiter(cands, dtype=np.int64, count=len(cands))
                    sims = (FUZZY_SIGS[idx_arr] == sig[None, :]).mean(axis=1)
                    best_pos = int(np.argmax(sims))
                    best_j = float(sims[best_pos])
                    if best_j >= FUZZY_THRESHOLD:
                        m_idx = int(idx_arr[best_pos])
                        d_raw = float(FUZZY_D[m_idx])
                        a_raw = float(FUZZY_A[m_idx])
                        b_idx = int(FUZZY_B[m_idx])
                        n_subj = int(FUZZY_N[m_idx])
                        rel = (best_j ** 1.5) * (n_subj / (n_subj + ITEM_REL_K))
                        d_eff = rel * d_raw
                        a_eff = 1.0 + 0.35 * rel * (a_raw - 1.0)
                        var_d = 0.15 * (1.0 - best_j)
                        res = (ck, float(d_eff), float(a_eff), int(b_idx), float(var_d), True)
                        if len(_item_cache) < 120000:
                            _item_cache[cache_key] = res
                        return res

    # Tier 3: Explanatory IRT (LLTM) from Text & Structured Item Features
    d_lltm = 0.0
    a_lltm = 1.0
    b_idx_feat = -1
    is_rec = False

    if not DISABLE_LLTM and W_LLTM_D is not None:
        x_vec = _extract_item_vec(content, feats)
        raw_d = float(np.dot(x_vec, W_LLTM_D))
        dom_idx = -1
        if W_DOM is not None and W_DOM.shape[1] > 0:
            logits = x_vec @ W_DOM
            dom_idx = int(np.argmax(logits))

        if not DISABLE_FUZZY_LOOKUP and feats and feats in FEAT_TABLE:
            fd, fb, fn = FEAT_TABLE[feats]
            w_f = min(0.70, fn / (fn + 5.0))
            d_lltm = float(np.clip((1.0 - w_f) * (0.40 * raw_d) + w_f * fd, -1.35, 1.35))
            b_idx_feat = fb
            is_rec = True
            if W_LLTM_A is not None:
                raw_a = 1.0 + 0.18 * float(np.dot(x_vec, W_LLTM_A))
                a_lltm = float(np.clip(raw_a, 0.82, 1.25))
        elif not STRICT_LOBO and feats and feats.lower() not in ("", "none", "nan", "null") and any(
            k in feats.lower() for k in ("competition=", "problem_idx=", "lang=", "website=", "paper=")
        ):
            # Known structured feature schema: use LLTM easiness and inferred domain with clean BENCH_M
            d_lltm = float(np.clip(0.38 * raw_d, -0.95, 0.95))
            b_idx_feat = dom_idx
            is_rec = bool(dom_idx >= 0)
        else:
            # Completely unseen benchmark schema: conservative structural complexity signal
            d_struct = -0.06 * (float(x_vec[1]) - 0.65) - 0.05 * float(x_vec[16]) - 0.04 * float(x_vec[15])
            d_lltm = float(np.clip(d_struct, -0.15, 0.15))

    var_d = 0.18 if is_rec else 0.06
    res = (ck, float(d_lltm), float(a_lltm), int(b_idx_feat), float(var_d), is_rec)
    if len(_item_cache) < 120000:
        _item_cache[cache_key] = res
    return res


def _same_subject(a: dict, b: dict) -> bool:
    return all(str(a.get(k) or "").strip() == str(b.get(k) or "").strip() for k in _SUBJ_KEYS)


def _fp(s: dict) -> str:
    return "|".join(str(s.get(k) or "").strip().lower() for k in _FP_KEYS)


def _prior_subject_ability(subject: dict, b_idx: int, n_own: int) -> tuple[float, float, str | None]:
    """Compute subject prior (m0, s0, matched_subj_key) for benchmark index b_idx."""
    if not BENCH_M:
        return -0.25, 0.90, None

    fp_str = _fp(subject)
    nname = str(subject.get("normalized_name") or "").strip().lower()
    reas = str(subject.get("reasoning_effort") or "").strip().lower()

    # 1. Exact subject match on this benchmark suite
    if 0 <= b_idx < len(BENCH_M):
        k_fp = f"{b_idx}#{fp_str}"
        exact_th = SUBJ_THETA.get(k_fp)
        if exact_th is not None:
            return exact_th, 0.45, k_fp

        if nname and reas:
            k_nr = f"{b_idx}#nr:{nname}|{reas}"
            nr_th = SUBJ_THETA.get(k_nr)
            if nr_th is not None:
                return nr_th, 0.55, k_nr

        if nname:
            k_nm = f"{b_idx}#name:{nname}"
            name_th = SUBJ_THETA.get(k_nm)
            if name_th is not None:
                return name_th, 0.65, k_nm

    # 2. Cross-suite subject z-score if this model appeared in ANY other benchmark in measurement-db
    seen_zs = []
    for bi in range(len(BENCH_M)):
        th_bi = SUBJ_THETA.get(f"{bi}#{fp_str}")
        if th_bi is None and nname and reas:
            th_bi = SUBJ_THETA.get(f"{bi}#nr:{nname}|{reas}")
        if th_bi is None and nname:
            th_bi = SUBJ_THETA.get(f"{bi}#name:{nname}")
        if th_bi is not None:
            seen_zs.append((th_bi - BENCH_M[bi]) / max(BENCH_S[bi], 0.5))

    # 3. Metadata regression z-score
    z_meta = 0.0
    if W_SUBJ is not None:
        x_s = _extract_subject_vec(subject)
        if x_s[1] > 0.5:
            z_meta = float(np.clip(np.dot(x_s, W_SUBJ), -1.6, 1.6))

    if seen_zs:
        z_subj = 0.72 * float(np.mean(seen_zs)) + 0.20 * z_meta
        s_mult = 0.75
    else:
        z_subj = 0.22 * z_meta
        s_mult = 0.95

    if 0 <= b_idx < len(BENCH_M):
        m0 = BENCH_M[b_idx] + z_subj * BENCH_S[b_idx]
        raw_s0 = BENCH_S[b_idx] * s_mult
        if n_own <= 1:
            s0 = min(raw_s0, 1.05)
        else:
            s0 = min(raw_s0, 1.35)
        return float(m0), float(s0), None

    base_m = -0.38
    base_s = 0.85 if n_own <= 2 else 1.10
    return float(base_m + 0.40 * z_subj), float(base_s), None


def _posterior_2pl(ys: list[float], ds: list[float], a_s: list[float], m0: float, s0: float) -> tuple[float, float]:
    """Newton-Raphson MAP + Laplace posterior variance for 2PL ability theta_s ~ N(m0, s0^2)."""
    t = m0
    iv = 1.0 / (s0 * s0)
    h = iv
    for _ in range(25):
        g = -(t - m0) * iv
        h = iv
        for y, d, a in zip(ys, ds, a_s):
            p = _sig(a * (t + d))
            g += a * (y - p)
            h += (a * a) * p * (1.0 - p)
        step = g / h
        t += max(-1.5, min(1.5, step))
        if abs(step) < 1e-6:
            break
    return t, 1.0 / h


def predict(input: list, labeled: list | None = None) -> float:
    subject, item = input[0], input[1]
    bench = str(item.get("benchmark_id") or "").strip()

    ck_t, d_t, a_t, b_idx_t, var_d_t, is_rec_t = _resolve_item(item)

    own_ys: list[float] = []
    own_ds: list[float] = []
    own_as: list[float] = []
    own_cks: list[int] = []
    own_b_hits: list[int] = []

    other_ys: list[float] = []
    same_item_other_ys: list[float] = []

    for entry in labeled or ():
        try:
            (hs, hi), y = entry[0], float(entry[1])
        except Exception:
            continue
        if str(hi.get("benchmark_id") or "").strip() != bench:
            continue

        ck_h, d_h, a_h, b_idx_h, _, is_rec_h = _resolve_item(hi)
        if _same_subject(subject, hs):
            own_ys.append(y)
            own_ds.append(d_h if is_rec_h else 0.0)
            own_as.append(a_h if is_rec_h else 1.0)
            own_cks.append(ck_h)
            if is_rec_h and b_idx_h >= 0:
                own_b_hits.append(b_idx_h)
        else:
            other_ys.append(y)
            if ck_h == ck_t:
                same_item_other_ys.append(y)

    # Cross-subject anchor update for unseen items when another subject was evaluated on the exact same item
    if same_item_other_ys and not is_rec_t:
        n_same = len(same_item_other_ys)
        k_same = sum(same_item_other_ys)
        p_bench_other = (sum(other_ys) + 2.0) / (len(other_ys) + 4.0) if other_ys else 0.40
        p_item_emp = (k_same + 1.5 * p_bench_other) / (n_same + 1.5)
        d_emp = math.log(max(0.03, min(0.97, p_item_emp)) / (1.0 - max(0.03, min(0.97, p_item_emp)))) - math.log(
            p_bench_other / (1.0 - p_bench_other)
        )
        w_emp = n_same / (n_same + 2.5)
        d_t = (1.0 - w_emp) * d_t + w_emp * d_emp
        var_d_t *= (1.0 - 0.5 * w_emp)

    # Regime A: Recognized Benchmark Item (Tier 1 or high-confidence Tier 2 hit)
    if is_rec_t and 0 <= b_idx_t < len(BENCH_M):
        n_own = len(own_ys)
        m0, s0, matched_skey = _prior_subject_ability(subject, b_idx_t, n_own)

        # Gentle cross-subject benchmark mean calibration if other subjects were evaluated on this benchmark
        if matched_skey is None and len(other_ys) >= 6 and n_own <= 3:
            p_oth = (sum(other_ys) + 2.0) / (len(other_ys) + 4.0)
            logit_oth = math.log(p_oth / (1.0 - p_oth))
            w_oth = min(0.25, len(other_ys) / (len(other_ys) + 30.0))
            m0 = (1.0 - w_oth) * m0 + w_oth * logit_oth

        t_hat, v_theta = _posterior_2pl(own_ys, own_ds, own_as, m0, s0)
        total_var = v_theta + var_d_t
        denom = math.sqrt(1.0 + (math.pi / 8.0) * (a_t * a_t) * total_var)
        p_2pl = _sig(a_t * (t_hat + d_t) / denom)

        # Check direct empirical (subject, item) lookup if subject matched this benchmark
        if matched_skey is not None and not DISABLE_RESP_LOOKUP:
            y_emp = _lookup_resp(matched_skey, ck_t)
            if y_emp is not None:
                # Verify consistency with any revealed in-stream labels for this subject
                n_check = 0
                err_sum = 0.0
                for ck_h, y_h in zip(own_cks, own_ys):
                    yh_emp = _lookup_resp(matched_skey, ck_h)
                    if yh_emp is not None:
                        n_check += 1
                        err_sum += abs(y_h - yh_emp)
                if n_check == 0:
                    w_direct = 0.35 if "#nr:" not in matched_skey and "#name:" not in matched_skey else 0.20
                else:
                    mean_err = err_sum / n_check
                    if mean_err <= 0.22:
                        w_direct = min(0.65, 0.35 + 0.06 * n_check)
                    elif mean_err <= 0.38:
                        w_direct = 0.15
                    else:
                        w_direct = 0.0
                if w_direct > 0.0:
                    y_smooth = 0.035 + 0.930 * y_emp
                    p_2pl = (1.0 - w_direct) * p_2pl + w_direct * y_smooth

        return float(min(P_MAX, max(P_MIN, p_2pl)))

    # Regime B: Unrecognised / Cold-Start Benchmark Item (Damped Beta-Binomial + LLTM)
    n_own = len(own_ys)
    k_own = sum(own_ys)

    # Progressive Beta prior strength: stronger damping at n_own <= 2 prevents single-label Brier spikes
    if n_own <= 1:
        n0 = 4.60
    elif n_own <= 3:
        n0 = 3.80
    else:
        n0 = 3.10
    base_p = 0.398

    if len(other_ys) >= 4 and n_own <= 5:
        p_other = sum(other_ys) / len(other_ys)
        w_other = min(0.35, len(other_ys) / (len(other_ys) + 25.0)) * (1.0 - n_own / 7.0)
        base_p = (1.0 - w_other) * base_p + w_other * p_other

    m0_s, _, _ = _prior_subject_ability(subject, -1, n_own)
    meta_shift = m0_s - (-0.38)
    p_prior = _sig(math.log(base_p / (1.0 - base_p)) + 0.35 * meta_shift)

    prior_a = p_prior * n0
    p_anchor = (prior_a + k_own) / (n0 + n_own)
    logit_anchor = math.log(max(0.015, min(0.985, p_anchor)) / (1.0 - max(0.015, min(0.985, p_anchor))))

    mean_d_own = (sum(own_ds) / len(own_ds)) if own_ds else 0.0
    rel_d = d_t - 0.85 * mean_d_own
    if abs(rel_d) < 1e-6 and not same_item_other_ys:
        return float(min(P_MAX, max(P_MIN, p_anchor)))

    p = _sig(logit_anchor + a_t * rel_d)
    return float(min(P_MAX, max(P_MIN, p)))
```

---

### 4.4 Offline Pre-Calibration & Packaging Script (`analysis/build_v8_all.py`)

```python
"""All-in-One Builder, Evaluator, and Packager for Submission Version 7 / 8.

1. Downloads compact formatted_tables/{items,responses,subjects}.parquet for all candidate benchmarks
   in aims-foundations/measurement-db.
2. Fits aligned 2PL IRT + Direct Empirical (Subject, Item) Lookup + Subject Metadata Prior + LLTM.
3. Saves `model_weights_v7.npz` / `model_weights_v8.npz` and packages `my_submission7.zip`.
3. Saves `model_weights_v7.npz` / `model_weights_v8.npz` and packages `submission.zip`.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import unicodedata
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
TOKEN = os.environ.get("HF_TOKEN")
REPO_ID = "aims-foundations/measurement-db"

LOCAL_SIX = ["matharena", "mmdocrag", "multi_swebench", "real_webagents", "researchcodebench", "swe_rebench"]
EXTRA_ROOT_BENCHES = [
    "braveguard", "dtap_bench", "erbench", "exploitgym", "medagentboard", "mergebench",
    "morqa", "mtbench", "naturebench", "nyu_ctf_bench", "os_harm", "perfcodebench",
    "programbench", "pxplore", "radar", "realtimeqa", "reliancescope",
    "robust_reasoning_benchmark", "scbench_long", "sgrades", "sketchjudge", "summeval",
    "swebench_live", "tabarena", "txbench_pp", "ultrafeedback",
]
CODABENCH_EVAL_SIZES = {44, 50, 54, 56, 57, 58, 60, 71, 72, 75, 113}

NPERM, BANDS, ROWS = 64, 16, 4
_MERSENNE = (1 << 31) - 1
_rs = np.random.RandomState(20261027)
_A = _rs.randint(1, _MERSENNE, size=NPERM).astype(np.uint64)
_B = _rs.randint(0, _MERSENNE, size=NPERM).astype(np.uint64)
_WS = re.compile(r"\s+")
_TOK = re.compile(r"\w+", re.UNICODE)
HASH_DIM = 2048

FP_KEYS = ("normalized_name", "provider", "release_date", "harness", "reasoning_effort", "harness_version")


def h64_str(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "little")


def exact_h64(text: str) -> int:
    return h64_str(str(text).strip())


def canon(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text))
    return _WS.sub(" ", s.replace("\u00a0", " ")).strip().casefold()


def canon_h64(text: str) -> int:
    return h64_str(canon(text))


def shingle_set(text: str) -> set[int]:
    toks = _TOK.findall(canon(text))
    if len(toks) < 3:
        return set()
    k = 3 if len(toks) < 25 else 5
    return {zlib.crc32(" ".join(toks[i : i + k]).encode("utf-8")) for i in range(len(toks) - k + 1)}


def minhash(shingles: set[int]) -> np.ndarray | None:
    if not shingles:
        return None
    arr = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))
    return ((arr[None, :] * _A[:, None] + _B[:, None]) % np.uint64(_MERSENNE)).min(axis=1).astype(np.uint32)


def fit_suite_2pl(rp: pd.DataFrame) -> tuple[dict, dict, dict, dict, float, float, pd.DataFrame]:
    """Fit regularized 2PL IRT model on a benchmark suite:
       P(Y_{si} = 1) = sigma(a_i * (theta_s + d_i)), with mean(d_i) == 0.0.
    """
    rp = rp.dropna(subset=["subject_id", "item_id", "response"]).copy()
    rp["response"] = pd.to_numeric(rp["response"], errors="coerce")
    rp = rp.dropna(subset=["response"])
    rp = rp[(rp["response"] >= 0.0) & (rp["response"] <= 1.0)]
    if len(rp) == 0:
        return {}, {}, {}, {}, -0.35, 0.85, pd.DataFrame()

    rp["y_bin"] = (rp["response"] >= 0.5).astype(np.float64)
    agg = rp.groupby(["subject_id", "item_id"]).agg(
        k=("y_bin", "sum"),
        n=("y_bin", "count"),
        y_frac=("response", "mean"),
    ).reset_index()

    subjs = sorted(agg["subject_id"].unique())
    items = sorted(agg["item_id"].unique())
    s_map = {s: idx for idx, s in enumerate(subjs)}
    i_map = {it: idx for idx, it in enumerate(items)}

    S, I = len(subjs), len(items)
    s_idx = agg["subject_id"].map(s_map).values
    i_idx = agg["item_id"].map(i_map).values
    k_val = agg["k"].values.astype(np.float64)
    n_val = agg["n"].values.astype(np.float64)

    p_global = float(np.clip(k_val.sum() / max(n_val.sum(), 1.0), 0.03, 0.97))
    mu0 = math.log(p_global / (1.0 - p_global))

    theta = np.full(S, mu0, dtype=np.float64)
    d = np.zeros(I, dtype=np.float64)
    a = np.ones(I, dtype=np.float64)

    reg_theta, reg_d, reg_a = 0.35, 1.60, 4.50

    for it_step in range(18):
        z = np.clip(a[i_idx] * (theta[s_idx] + d[i_idx]), -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        res = k_val - n_val * p
        w = n_val * p * (1.0 - p)

        g_s = np.bincount(s_idx, weights=a[i_idx] * res, minlength=S) - reg_theta * (theta - mu0)
        h_s = np.bincount(s_idx, weights=(a[i_idx] ** 2) * w, minlength=S) + reg_theta
        theta += np.clip(g_s / h_s, -1.5, 1.5)

        z = np.clip(a[i_idx] * (theta[s_idx] + d[i_idx]), -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        res = k_val - n_val * p
        w = n_val * p * (1.0 - p)

        g_i = np.bincount(i_idx, weights=a[i_idx] * res, minlength=I) - reg_d * d
        h_i = np.bincount(i_idx, weights=(a[i_idx] ** 2) * w, minlength=I) + reg_d
        d += np.clip(g_i / h_i, -1.5, 1.5)
        d_mean = float(np.mean(d))
        d -= d_mean
        theta += d_mean

        if S >= 5 and it_step >= 4:
            diff = theta[s_idx] + d[i_idx]
            z = np.clip(a[i_idx] * diff, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            res = k_val - n_val * p
            w = n_val * p * (1.0 - p)

            g_a = np.bincount(i_idx, weights=diff * res, minlength=I) - reg_a * (a - 1.0)
            h_a = np.bincount(i_idx, weights=(diff ** 2) * w, minlength=I) + reg_a
            a = np.clip(a + 0.5 * (g_a / h_a), 0.55, 1.85)

    item_n_subj = np.bincount(i_idx, minlength=I)
    theta_dict = {s: float(theta[idx]) for idx, s in enumerate(subjs)}
    d_dict = {it: float(d[idx]) for idx, it in enumerate(items)}
    a_dict = {it: float(a[idx]) for idx, it in enumerate(items)}
    n_dict = {it: int(item_n_subj[idx]) for idx, it in enumerate(items)}

    theta_mean = float(np.mean(theta))
    theta_sd = float(np.clip(np.std(theta), 0.55, 1.25))
    return theta_dict, d_dict, a_dict, n_dict, theta_mean, theta_sd, agg
```

