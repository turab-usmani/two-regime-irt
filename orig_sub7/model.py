"""Predictive AI Evaluation Challenge - Submission Version 7.

Explanatory 2PL Item Response Theory (EIRT) + Multi-Tier Item Recognition + Cross-Subject Online 2PL Calibration:
1. Tier 1 (Exact & Canonical Content Hash Match):
   - SHA-256 exact match and NFKC + whitespace/case-canonicalised SHA-256 lookup into 2PL parameters (d_i, a_i, b_idx, n_subj).
2. Tier 2 (Fuzzy MinHash/LSH Shingle + Structured item_features Match):
   - 64-permutation MinHash with 16x4 LSH banding over word shingles (catches prompt wrappers, truncations, edits)
     plus empirical difficulty lookup on structured `item_features` strings.
3. Tier 3 (Explanatory IRT / LLTM for Cold-Start Unseen Items):
   - Predicts item easiness d_hat_i, discrimination a_hat_i, and latent benchmark domain from prompt complexity covariates
     and hashed word/feature n-grams, guaranteeing strictly positive within-pair item Resolution even when lookup misses.
4. Hierarchical Subject Metadata Prior + Joint Cross-Subject Online 2PL Updater:
   - Infers prior ability theta_{s,0} from subject metadata (release_date, reasoning_effort, normalized_name, provider, harness)
     aligned to the inferred benchmark domain.
   - Pools all observations in the global `labeled` list across subjects on the same `benchmark_id`:
     * Updates empirical item easiness d_i when another subject has been evaluated on the same item hash.
     * Calibrates benchmark-level difficulty shift from other subjects' revealed labels on the same benchmark.
   - Integrates over posterior variance via probit convolution:
     p_{si} = sigma( a_i * (theta_s + d_i) / sqrt(1 + (pi / 8) * a_i^2 * (var_theta + var_d)) ).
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
ITEM_REL_K = 4.0
MIN_ITEM_SUBJECTS = 3

NPERM, BANDS, ROWS = 64, 16, 4
FUZZY_THRESHOLD = 0.58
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
ITEM_EXACT: dict[str, tuple[float, float, int, int]] = {}
ITEM_CANON: dict[str, tuple[float, float, int, int]] = {}
FEAT_TABLE: dict[str, tuple[float, int, int]] = {}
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

# Optional mask for strict LOBO / ablation testing in local harness
DISABLE_EXACT_LOOKUP = False
DISABLE_FUZZY_LOOKUP = False
DISABLE_LLTM = False
STRICT_LOBO = False


def _load_weights(path: Path) -> None:
    global FUZZY_SIGS, FUZZY_D, FUZZY_A, FUZZY_B, FUZZY_N, BENCH_M, BENCH_S
    global W_SUBJ, W_LLTM_D, W_LLTM_A, W_DOM, LSH_BUCKETS
    if not path.exists():
        return
    try:
        with np.load(path, allow_pickle=False) as z:
            ex_keys = z["ex_keys"]
            cn_keys = z["cn_keys"]
            item_d = z["item_d"]
            item_a = z["item_a"]
            item_b = z["item_b"]
            item_n = z["item_n"]
            for ek, ck, d, a, b, n in zip(ex_keys, cn_keys, item_d, item_a, item_b, item_n):
                rec = (float(d), float(a), int(b), int(n))
                ek_s = str(ek)
                ck_s = str(ck)
                if ek_s not in ITEM_EXACT or rec[3] > ITEM_EXACT[ek_s][3]:
                    ITEM_EXACT[ek_s] = rec
                if ck_s not in ITEM_CANON or rec[3] > ITEM_CANON[ck_s][3]:
                    ITEM_CANON[ck_s] = rec

            for fk, fd, fb, fn in zip(z["feat_keys"], z["feat_d"], z["feat_b"], z["feat_n"]):
                FEAT_TABLE[str(fk)] = (float(fd), int(fb), int(fn))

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

            BENCH_M = [float(x) for x in z["bench_m"]]
            BENCH_S = [float(x) for x in z["bench_s"]]
            SUBJ_THETA.clear()
            for k, v in zip(z["subj_keys"], z["subj_theta"]):
                SUBJ_THETA[str(k)] = float(v)

            W_SUBJ = z["w_subj"].astype(np.float32)
            W_LLTM_D = z["w_lltm_d"].astype(np.float32)
            W_LLTM_A = z["w_lltm_a"].astype(np.float32)
            W_DOM = z["W_dom"].astype(np.float32)
    except Exception:
        pass


_load_weights(_WEIGHTS)

_item_cache: dict[tuple[str, str], tuple[str, float, float, int, float, np.ndarray]] = {}


def _sig(x: float) -> float:
    if x >= 25.0:
        return 1.0
    if x <= -25.0:
        return 0.0
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _exact_key(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def _canon(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    return _WS.sub(" ", s.replace("\u00a0", " ")).strip().casefold()


def _canon_key(text: str) -> str:
    return hashlib.sha256(_canon(text).encode("utf-8")).hexdigest()[:16]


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


def _resolve_item(item: dict) -> tuple[str, float, float, int, float, np.ndarray]:
    """Multi-tier item resolution returning:
       (canon_hash, d_eff, a_eff, b_idx, var_d, domain_probs)
       where d_eff is shrunk item easiness, a_eff is discrimination, b_idx is benchmark suite index
       (-1 if unseen), var_d is epistemic uncertainty of d_eff, and domain_probs is soft suite membership.
    """
    content = str(item.get("item_content") or "")
    feats = str(item.get("item_features") or "").strip()
    cache_key = (content, feats)
    hit = _item_cache.get(cache_key)
    if hit is not None:
        return hit

    ck = _canon_key(content)

    # Tier 1: Exact or Canonical Hash Lookup
    if not DISABLE_EXACT_LOOKUP:
        ek = _exact_key(content)
        rec = ITEM_EXACT.get(ek) or ITEM_CANON.get(ck)
        if rec is not None and rec[3] >= MIN_ITEM_SUBJECTS:
            d_raw, a_raw, b_idx, n_subj = rec
            rel = n_subj / (n_subj + ITEM_REL_K)
            d_eff = rel * d_raw
            a_eff = 1.0 + 0.15 * rel * (a_raw - 1.0)
            var_d = 0.0
            dom_p = np.zeros(len(BENCH_M) or 6, dtype=np.float32)
            if 0 <= b_idx < len(dom_p):
                dom_p[b_idx] = 1.0
            res = (ck, float(d_eff), float(a_eff), int(b_idx), float(var_d), dom_p)
            if len(_item_cache) < 100000:
                _item_cache[cache_key] = res
            return res

    # Tier 2: Fuzzy MinHash/LSH Shingle Lookup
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
                        a_eff = 1.0 + 0.55 * rel * (a_raw - 1.0)
                        var_d = 0.15 * (1.0 - best_j)
                        dom_p = np.zeros(len(BENCH_M) or 6, dtype=np.float32)
                        if 0 <= b_idx < len(dom_p):
                            dom_p[b_idx] = 1.0
                        res = (ck, float(d_eff), float(a_eff), int(b_idx), float(var_d), dom_p)
                        if len(_item_cache) < 100000:
                            _item_cache[cache_key] = res
                        return res

    # Tier 3: Explanatory IRT (LLTM) from Text & Structured Item Features
    d_lltm = 0.0
    a_lltm = 1.0
    b_idx_feat = -1
    dom_p = np.ones(len(BENCH_M) or 6, dtype=np.float32) / max(len(BENCH_M), 1)

    if not DISABLE_LLTM and W_LLTM_D is not None:
        x_vec = _extract_item_vec(content, feats)
        raw_d = float(np.dot(x_vec, W_LLTM_D))
        if W_DOM is not None:
            logits = x_vec @ W_DOM
            logits = logits - float(np.max(logits))
            exp_l = np.exp(np.clip(logits * 2.0, -15.0, 15.0))
            dom_p = (exp_l / np.sum(exp_l)).astype(np.float32)

        # Blend structured item_features lookup when available, otherwise use conservative LLTM text difficulty
        if not DISABLE_FUZZY_LOOKUP and feats in FEAT_TABLE:
            fd, fb, fn = FEAT_TABLE[feats]
            w_f = min(0.65, fn / (fn + 5.0))
            d_lltm = float(np.clip((1.0 - w_f) * (0.45 * raw_d) + w_f * fd, -1.35, 1.35))
            b_idx_feat = fb
            dom_p = np.zeros(len(BENCH_M) or 6, dtype=np.float32)
            if 0 <= fb < len(dom_p):
                dom_p[fb] = 1.0
            if W_LLTM_A is not None:
                raw_a = 1.0 + 0.20 * float(np.dot(x_vec, W_LLTM_A))
                a_lltm = float(np.clip(raw_a, 0.80, 1.25))
        elif not STRICT_LOBO and feats and feats.lower() not in ("", "none", "nan", "null") and any(
            k in feats.lower() for k in ("competition=", "problem_idx=", "lang=", "website=", "paper=", "tier=")
        ):
            # Known structured feature schema (new item within known benchmark domain)
            d_lltm = float(np.clip(0.38 * raw_d, -0.95, 0.95))
            b_idx_feat = int(np.argmax(dom_p))
        else:
            # Completely unseen benchmark schema: use ultra-shrunk structural complexity signal (log length, math/code syntax)
            # This generates positive within-pair Resolution without hurting Reliability!
            d_struct = -0.05 * (float(x_vec[1]) - 0.65) - 0.04 * float(x_vec[16]) - 0.03 * float(x_vec[15])
            d_lltm = float(np.clip(d_struct, -0.12, 0.12))

    var_d = 0.20 if b_idx_feat >= 0 else 0.05
    res = (ck, float(d_lltm), float(a_lltm), int(b_idx_feat), float(var_d), dom_p)
    if len(_item_cache) < 100000:
        _item_cache[cache_key] = res
    return res


def _same_subject(a: dict, b: dict) -> bool:
    return all(str(a.get(k) or "").strip() == str(b.get(k) or "").strip() for k in _SUBJ_KEYS)


def _fp(s: dict) -> str:
    return "|".join(str(s.get(k) or "").strip().lower() for k in _FP_KEYS)


def _prior_subject_ability(subject: dict, b_idx: int, dom_p: np.ndarray) -> tuple[float, float]:
    """Compute subject prior (m0, s0) for known benchmark index or soft domain distribution."""
    if not BENCH_M:
        return -0.20, 1.10

    fp_str = _fp(subject)
    nname = str(subject.get("normalized_name") or "").strip().lower()

    # 1. If benchmark suite is identified and subject was seen in public data on that suite
    if 0 <= b_idx < len(BENCH_M):
        exact_th = SUBJ_THETA.get(f"{b_idx}#{fp_str}")
        if exact_th is not None:
            return exact_th, 0.55
        name_th = SUBJ_THETA.get(f"{b_idx}#name:{nname}")
        if name_th is not None:
            return name_th, 0.70

    # 2. Check if subject was seen in ANY public suite to infer their cross-suite standardized z-score
    seen_zs = []
    for bi in range(len(BENCH_M)):
        th_bi = SUBJ_THETA.get(f"{bi}#{fp_str}")
        if th_bi is None and nname:
            th_bi = SUBJ_THETA.get(f"{bi}#name:{nname}")
        if th_bi is not None:
            seen_zs.append((th_bi - BENCH_M[bi]) / max(BENCH_S[bi], 0.5))

    # 3. Metadata regression z-score
    z_meta = 0.0
    if W_SUBJ is not None:
        x_s = _extract_subject_vec(subject)
        if x_s[1] > 0.5:  # has metadata
            z_meta = float(np.clip(np.dot(x_s, W_SUBJ), -1.8, 1.8))

    if seen_zs:
        z_subj = 0.70 * float(np.mean(seen_zs)) + 0.20 * z_meta
        s_mult = 0.80
    else:
        z_subj = 0.12 * z_meta
        s_mult = 1.00

    if 0 <= b_idx < len(BENCH_M):
        m0 = BENCH_M[b_idx] + z_subj * BENCH_S[b_idx]
        s0 = BENCH_S[b_idx] * s_mult
        return float(m0), float(s0)

    # For unseen benchmark: soft-average benchmark base rate (-0.43 logit = ~0.394 base rate) + metadata shift
    base_m = -0.43
    base_s = 1.15
    m0 = base_m + 0.45 * z_subj
    s0 = base_s
    return float(m0), float(s0)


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
        t += max(-2.0, min(2.0, step))
        if abs(step) < 1e-6:
            break
    return t, 1.0 / h


def predict(input: list, labeled: list | None = None) -> float:
    subject, item = input[0], input[1]
    bench = str(item.get("benchmark_id") or "").strip()

    ck_t, d_t, a_t, b_idx_t, var_d_t, dom_p_t = _resolve_item(item)

    # Scan global `labeled` list for:
    # (a) THIS subject's labels on THIS benchmark_id
    # (b) OTHER subjects' labels on THIS benchmark_id (for benchmark base rate & shared item calibration!)
    own_ys: list[float] = []
    own_ds: list[float] = []
    own_as: list[float] = []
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

        ck_h, d_h, a_h, b_idx_h, _, _ = _resolve_item(hi)
        if _same_subject(subject, hs):
            own_ys.append(y)
            own_ds.append(d_h)
            own_as.append(a_h)
            if b_idx_h >= 0:
                own_b_hits.append(b_idx_h)
        else:
            other_ys.append(y)
            if ck_h == ck_t:
                same_item_other_ys.append(y)

    # Determine effective benchmark suite index if recognized in target or own labels
    eff_b_idx = b_idx_t
    if eff_b_idx < 0 and own_b_hits:
        eff_b_idx = max(set(own_b_hits), key=own_b_hits.count)

    # Update target item easiness d_t if other subjects in the draw already revealed labels on this exact item!
    if same_item_other_ys and b_idx_t < 0:
        n_same = len(same_item_other_ys)
        k_same = sum(same_item_other_ys)
        # Empirical log-odds shift from cross-subject anchor observations on this item
        p_bench_other = (sum(other_ys) + 2.0) / (len(other_ys) + 4.0) if other_ys else 0.42
        p_item_emp = (k_same + 1.5 * p_bench_other) / (n_same + 1.5)
        d_emp = math.log(max(0.03, min(0.97, p_item_emp)) / (1.0 - max(0.03, min(0.97, p_item_emp)))) - math.log(
            p_bench_other / (1.0 - p_bench_other)
        )
        w_emp = n_same / (n_same + 2.5)
        d_t = (1.0 - w_emp) * d_t + w_emp * d_emp
        var_d_t *= (1.0 - 0.5 * w_emp)

    # Regime A: Recognized Public Benchmark Item (Tier 1 or Tier 2 hit)
    if eff_b_idx >= 0 and b_idx_t >= 0:
        m0, s0 = _prior_subject_ability(subject, eff_b_idx, dom_p_t)
        t_hat, v_theta = _posterior_2pl(own_ys, own_ds, own_as, m0, s0)
        total_var = v_theta + var_d_t
        denom = math.sqrt(1.0 + (math.pi / 8.0) * (a_t * a_t) * total_var)
        p = _sig(a_t * (t_hat + d_t) / denom)
        return float(min(P_MAX, max(P_MIN, p)))

    # Regime B: Unrecognised / Cold-Start Benchmark Item (Explanatory IRT + Stabilized Beta-Binomial Anchor)
    # 1. Empirical Bayes Beta-binomial base rate anchor
    base_a = 1.35
    base_b = 2.05
    n0 = base_a + base_b  # 3.40

    # Cross-subject benchmark base rate pooling (active when n_own <= 5 so it helps cold-start without dragging asymptote)
    if len(other_ys) >= 4 and len(own_ys) <= 5:
        p_other = sum(other_ys) / len(other_ys)
        w_other = min(0.35, len(other_ys) / (len(other_ys) + 25.0)) * (1.0 - len(own_ys) / 7.0)
        blended = (1.0 - w_other) * (base_a / n0) + w_other * p_other
        base_a = blended * n0
        base_b = (1.0 - blended) * n0

    # Subject metadata prior adjustment
    m0_s, _ = _prior_subject_ability(subject, -1, dom_p_t)
    meta_shift = m0_s - (-0.43)  # relative to baseline logit
    p_prior = _sig(math.log(base_a / base_b) + 0.45 * meta_shift)
    prior_a = p_prior * n0
    prior_b = (1.0 - p_prior) * n0

    k_own = sum(own_ys)
    n_own = len(own_ys)
    p_anchor = (prior_a + k_own) / (n0 + n_own)
    logit_anchor = math.log(max(0.015, min(0.985, p_anchor)) / (1.0 - max(0.015, min(0.985, p_anchor))))

    # 2. Add Explanatory IRT (LLTM) within-pair item resolution + in-stream empirical item calibration!
    mean_d_own = (sum(own_ds) / len(own_ds)) if own_ds else 0.0
    rel_d = d_t - 0.85 * mean_d_own
    if abs(rel_d) < 1e-6 and not same_item_other_ys:
        return float(min(P_MAX, max(P_MIN, p_anchor)))

    # Preserve exact p_anchor mean calibration while adding item-level discrimination rel_d
    p = _sig(logit_anchor + a_t * rel_d)

    return float(min(P_MAX, max(P_MIN, p)))

