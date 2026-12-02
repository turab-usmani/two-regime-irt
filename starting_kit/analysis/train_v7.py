"""Train Explanatory 2PL IRT + Multi-Tier Item Recognition + Subject Metadata Prior (v7).

Fits across all 6 public suites:
1. Joint Regularized 2PL IRT: P(Y_{si} = 1) = sigma(a_i * (theta_s + b_i))
   Accounting for repeated trials and fractional responses in response.parquet.
2. Explanatory IRT (LLTM) for unseen items (strictly evaluated out-of-fold & leave-one-suite-out):
   Predicts item easiness b_i, discrimination a_i, and domain membership from item_content
   and item_features using hashed TF-IDF n-grams + structural features + Ridge regression.
3. Hierarchical Subject Metadata Prior:
   Predicts subject ability vector theta_{s,0} across benchmark domains from
   (normalized_name, provider, release_date, harness, reasoning_effort, harness_version).
4. Saves compact artifact `my_sub7/model_weights_v7.npz` for fast runtime inference.
"""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
BENCHES = ["matharena", "mmdocrag", "multi_swebench", "real_webagents", "researchcodebench", "swe_rebench"]

NPERM, BANDS, ROWS = 64, 16, 4
_MERSENNE = (1 << 31) - 1
_rs = np.random.RandomState(20261027)
_A = _rs.randint(1, _MERSENNE, size=NPERM).astype(np.uint64)
_B = _rs.randint(0, _MERSENNE, size=NPERM).astype(np.uint64)
_WS = re.compile(r"\s+")
_TOK = re.compile(r"\w+", re.UNICODE)

HASH_DIM = 2048  # Hashed character/word n-gram dimension for fast stdlib runtime


def exact_key(text: str) -> str:
    return hashlib.sha256(str(text).strip().encode("utf-8")).hexdigest()[:16]


def canon(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text))
    return _WS.sub(" ", s.replace("\u00a0", " ")).strip().casefold()


def canon_key(text: str) -> str:
    return hashlib.sha256(canon(text).encode("utf-8")).hexdigest()[:16]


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


def extract_item_features_vec(content: str, item_features: str) -> np.ndarray:
    """Extract dense structural + hashed TF-IDF features for Explanatory IRT (LLTM).
    Pure stdlib + numpy so identical code runs inside model.py with zero dependencies.
    """
    c_str = str(content or "")
    f_str = str(item_features or "").strip()
    c_low = c_str.lower()
    f_low = f_str.lower()

    # 1. Dense hand-crafted psychometric complexity covariates (32 dims)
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

    # Mathematical / LaTeX / Code / Agent / RAG indicators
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

    # Parse structured item_features
    has_feats = 1.0 if (f_low not in ("", "none", "nan", "null")) else 0.0
    is_comp = 1.0 if "competition=" in f_low else 0.0
    is_lang = 1.0 if "lang=" in f_low else 0.0
    is_web = 1.0 if "website=" in f_low else 0.0
    is_paper = 1.0 if "paper=" in f_low else 0.0

    # Problem index in competition (e.g. problem_idx=1 is easy, problem_idx=6 or 15 is very hard!)
    prob_idx = 0.0
    has_prob_idx = 0.0
    m_idx = re.search(r"problem_idx=(\d+)", f_low)
    if m_idx:
        has_prob_idx = 1.0
        prob_idx = math.log1p(float(m_idx.group(1)))

    # Competition difficulty tier signals
    is_aime = 1.0 if "aime" in f_low else 0.0
    is_hmmt = 1.0 if ("hmmt" in f_low or "putnam" in f_low or "usamo" in f_low or "imo" in f_low) else 0.0
    is_amc = 1.0 if ("amc" in f_low or "smt" in f_low or "brumo" in f_low) else 0.0

    # Language difficulty signals in multi_swebench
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

    # 2. Hashed bag-of-tokens (word unigrams + bigrams + item_features tokens)
    hashed = np.zeros(HASH_DIM, dtype=np.float32)
    # Sample up to 400 words from start/middle/end for speed and coverage
    if len(words) > 400:
        w_sub = words[:200] + words[-200:]
    else:
        w_sub = words

    for w in w_sub:
        h = zlib.crc32(w.encode("utf-8"))
        idx = h % HASH_DIM
        sign = 1.0 if (h & (1 << 31)) else -1.0
        hashed[idx] += sign

    for i in range(len(w_sub) - 1):
        bg = w_sub[i] + "_" + w_sub[i + 1]
        h = zlib.crc32(bg.encode("utf-8"))
        idx = h % HASH_DIM
        sign = 1.0 if (h & (1 << 31)) else -1.0
        hashed[idx] += 0.7 * sign

    # Feature key-value tokens get high weight
    if f_low and has_feats:
        for kv in f_low.split(";"):
            kv = kv.strip()
            if not kv:
                continue
            h = zlib.crc32(("FEAT_" + kv).encode("utf-8"))
            idx = h % HASH_DIM
            sign = 1.0 if (h & (1 << 31)) else -1.0
            hashed[idx] += 2.5 * sign
            if "=" in kv:
                k_part = kv.split("=", 1)[0].strip()
                hk = zlib.crc32(("KEY_" + k_part).encode("utf-8"))
                hashed[hk % HASH_DIM] += 1.5 * (1.0 if (hk & (1 << 31)) else -1.0)

    norm = float(np.linalg.norm(hashed))
    if norm > 0:
        hashed /= norm

    return np.concatenate([dense, hashed])


def extract_subject_features_vec(subj: dict) -> np.ndarray:
    """Extract hierarchical subject covariates for cold-start ability prediction."""
    name = str(subj.get("normalized_name") or "").lower().strip()
    prov = str(subj.get("provider") or "").lower().strip()
    rel = str(subj.get("release_date") or "").strip()
    har = str(subj.get("harness") or "").lower().strip()
    reas = str(subj.get("reasoning_effort") or "").lower().strip()
    extra = str(subj.get("subject_features_extra") or "").lower().strip()

    has_meta = 1.0 if (name or prov or rel or har or reas) else 0.0

    # Parse release date into fractional years since 2024.0 (strongest predictor of frontier capability)
    rel_year = 0.0
    has_rel = 0.0
    m = re.match(r"(\d{4})-(\d{2})(?:-(\d{2}))?", rel)
    if m:
        has_rel = 1.0
        y = int(m.group(1))
        mo = int(m.group(2))
        dy = int(m.group(3) or 15)
        rel_year = (y + (mo - 1) / 12.0 + dy / 365.0) - 2024.5

    # Reasoning effort scale
    reas_val = 0.0
    if reas in ("high", "xhigh", "maximum", "max", "deep", "extended"):
        reas_val = 1.0
    elif reas in ("medium", "med", "standard", "default"):
        reas_val = 0.3
    elif reas in ("low", "minimal", "none", "off", "false"):
        reas_val = -0.6

    # Model family / capability tier indicators
    is_o1_o3_r1 = 1.0 if any(k in name for k in ("o1", "o3", "o4", "r1", "qwq", "thinking", "reasoner", "deepseek-r1")) else 0.0
    is_claude_35_37_4 = 1.0 if any(k in name for k in ("claude-3-5", "claude-3.5", "claude-3-7", "claude-3.7", "claude-4", "sonnet-4", "opus-4")) else 0.0
    is_gpt4o_41_5 = 1.0 if any(k in name for k in ("gpt-4o", "gpt-4.1", "gpt-4.5", "gpt-5")) else 0.0
    is_gemini_pro_2 = 1.0 if any(k in name for k in ("gemini-1.5-pro", "gemini-2", "gemini-2.5", "gemini-exp")) else 0.0
    is_mini_flash_haiku = 1.0 if any(k in name for k in ("mini", "flash", "haiku", "nano", "lite", "small", "7b", "8b", "3b", "1.5b")) else 0.0
    is_large_open = 1.0 if any(k in name for k in ("70b", "72b", "405b", "671b", "v3", "qwen2.5", "qwen3", "llama-3.1", "llama-3.3")) else 0.0

    # Provider indicators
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


def fit_suite_2pl(rp: pd.DataFrame) -> tuple[dict, dict, dict, float, float]:
    """Fit regularized 2PL IRT model on a benchmark suite:
       P(Y_{si} = 1) = sigma(a_i * (theta_s + d_i))
       Handles fractional responses and multiple trials per (s, i).
    """
    # Aggregate sum of y and count of trials per (subject_id, item_id)
    rp = rp.dropna(subset=["subject_id", "item_id", "response"]).copy()
    # Both fractional expected response and binary thresholded response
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

    S = len(subjs)
    I = len(items)
    s_idx = agg["subject_id"].map(s_map).values
    i_idx = agg["item_id"].map(i_map).values
    k_val = agg["k"].values.astype(np.float64)
    n_val = agg["n"].values.astype(np.float64)

    # Initialize via log-odds
    p_global = float(np.clip(k_val.sum() / max(n_val.sum(), 1.0), 0.05, 0.95))
    mu0 = math.log(p_global / (1.0 - p_global))

    theta = np.full(S, mu0, dtype=np.float64)
    d = np.zeros(I, dtype=np.float64)
    a = np.ones(I, dtype=np.float64)

    # Alternating coordinate Newton steps for fast, exact convergence on large sparse matrices
    reg_theta = 0.25
    reg_d = 1.50  # Shrink low-sample items toward 0
    reg_a = 4.00  # Strong log-normal prior around a_i = 1.0

    for it_step in range(18):
        # 1. Update theta_s given (d_i, a_i)
        z = np.clip(a[i_idx] * (theta[s_idx] + d[i_idx]), -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        res = k_val - n_val * p
        w = n_val * p * (1.0 - p)

        g_s = np.bincount(s_idx, weights=a[i_idx] * res, minlength=S) - reg_theta * (theta - mu0)
        h_s = np.bincount(s_idx, weights=(a[i_idx] ** 2) * w, minlength=S) + reg_theta
        theta += np.clip(g_s / h_s, -1.5, 1.5)

        # Center d_i so mean(d_i) = 0 (identifiability)
        # 2. Update d_i given (theta_s, a_i)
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

        # 3. Update discrimination a_i (only if S >= 5 subjects)
        if S >= 5 and it_step >= 4:
            diff = theta[s_idx] + d[i_idx]
            z = np.clip(a[i_idx] * diff, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            res = k_val - n_val * p
            w = n_val * p * (1.0 - p)

            g_a = np.bincount(i_idx, weights=diff * res, minlength=I) - reg_a * (a - 1.0)
            h_a = np.bincount(i_idx, weights=(diff ** 2) * w, minlength=I) + reg_a
            a = np.clip(a + 0.5 * (g_a / h_a), 0.45, 2.20)

    item_n_subj = np.bincount(i_idx, minlength=I)
    theta_dict = {s: float(theta[idx]) for idx, s in enumerate(subjs)}
    d_dict = {it: float(d[idx]) for idx, it in enumerate(items)}
    a_dict = {it: float(a[idx]) for idx, it in enumerate(items)}
    n_dict = {it: int(item_n_subj[idx]) for idx, it in enumerate(items)}

    theta_mean = float(np.mean(theta))
    theta_sd = float(max(np.std(theta), 0.65))
    return theta_dict, d_dict, a_dict, n_dict, theta_mean, theta_sd


def main():
    print("=== Step 1: Fitting 2PL IRT Across All 6 Raw Parquet Suites ===")
    all_items_rows = []
    bench_m = []
    bench_s = []
    subj_theta_map = {}
    subj_meta_rows = []

    # Load exact empirical-Bayes Rasch baseline from v4/v5 so Tier 1 anchors on proven scale
    v5_w = np.load(ROOT / "my_sub5" / "model_weights_v4.npz", allow_pickle=False)
    v5_item_d = {str(h): (float(d), int(b), int(n)) for h, d, b, n in zip(v5_w["hashes"], v5_w["item_d"], v5_w["item_b"], v5_w["item_n"])}
    v5_bench_m = [float(x) for x in v5_w["bench_m"]]
    v5_bench_s = [float(x) for x in v5_w["bench_s"]]
    v5_subj = {str(k): float(v) for k, v in zip(v5_w["subj_keys"], v5_w["subj_theta"])}

    fp_keys = ("normalized_name", "provider", "release_date", "harness", "reasoning_effort", "harness_version")

    for b_idx, b in enumerate(BENCHES):
        d_dir = ROOT / "data" / b
        rp = pd.read_parquet(d_dir / "response.parquet", columns=["subject_id", "item_id", "response"])
        it_df = pd.read_parquet(d_dir / "items.parquet")
        sb_df = pd.read_parquet(d_dir / "subjects.parquet").set_index("subject_id")

        theta_dict, d_dict, a_dict, n_dict, t_mean, t_sd = fit_suite_2pl(rp)
        bench_m.append(t_mean)
        bench_s.append(t_sd)
        # Anchor suite mean and sd to v5's proven empirical-Bayes scale
        t_mean_v5 = v5_bench_m[b_idx] if b_idx < len(v5_bench_m) else t_mean
        t_sd_v5 = v5_bench_s[b_idx] if b_idx < len(v5_bench_s) else t_sd
        shift = t_mean_v5 - t_mean
        bench_m.append(t_mean_v5)
        bench_s.append(t_sd_v5)
        print(f"  {b:18s}: {len(theta_dict):3d} subjects, {len(d_dict):4d} items | "
              f"theta={t_mean:+.3f}+/-{t_sd:.3f} | d_sd={np.std(list(d_dict.values())):.3f} | "
              f"theta={t_mean_v5:+.3f}+/-{t_sd_v5:.3f} | d_sd={np.std(list(d_dict.values())):.3f} | "
              f"a_range=[{min(a_dict.values()):.2f}, {max(a_dict.values()):.2f}]")

        # Record subject fingerprint and metadata vectors
        for sid, th in theta_dict.items():
            th_aligned = th + shift
            if sid in sb_df.index:
                s_row = sb_df.loc[sid]
                s_dict = {k: ("" if pd.isna(s_row.get(k)) else str(s_row.get(k)).strip()) for k in sb_df.columns}
                fp = "|".join(str(s_dict.get(k) or "").strip().lower() for k in fp_keys)
                subj_theta_map[f"{b_idx}#{fp}"] = th
                # Also store by normalized_name alone for robust fallback
                k_fp = f"{b_idx}#{fp}"
                subj_theta_map[k_fp] = v5_subj.get(k_fp, th_aligned)
                nname = str(s_dict.get("normalized_name") or "").strip().lower()
                if nname:
                    subj_theta_map.setdefault(f"{b_idx}#name:{nname}", []).append(th)
                    subj_theta_map.setdefault(f"{b_idx}#name:{nname}", []).append(subj_theta_map[k_fp])
                subj_meta_rows.append({
                    "b_idx": b_idx,
                    "suite": b,
                    "sid": sid,
                    "theta_norm": (th - t_mean) / max(t_sd, 0.5),
                    "theta_raw": th,
                    "theta_norm": (subj_theta_map[k_fp] - t_mean_v5) / max(t_sd_v5, 0.5),
                    "theta_raw": subj_theta_map[k_fp],
                    "x_subj": extract_subject_features_vec(s_dict),
                })

        # Record items
        # Record items (using v5's exact d_i where available, and 2PL aligned d_i - shift otherwise)
        for _, row in it_df.iterrows():
            iid = row["item_id"]
            if iid not in d_dict:
                continue
            content = str(row["content"] or "")
            feats = "" if pd.isna(row.get("item_features")) or row.get("item_features") is None else str(row.get("item_features"))
            ek = exact_key(content)
            ck = canon_key(content)
            if ek in v5_item_d:
                d_val, _, n_val = v5_item_d[ek]
            else:
                d_val = d_dict[iid] - shift
                n_val = n_dict[iid]
            all_items_rows.append({
                "b_idx": b_idx,
                "suite": b,
                "item_id": iid,
                "content": content,
                "item_features": feats,
                "d": d_dict[iid],
                "a": a_dict[iid],
                "n_subj": n_dict[iid],
                "ex_key": exact_key(content),
                "cn_key": canon_key(content),
                "d": float(d_val),
                "a": float(a_dict[iid]),
                "n_subj": int(n_val),
                "ex_key": ek,
                "cn_key": ck,
            })

    # Average any list values in subj_theta_map
    subj_theta_clean = {}
    for k, v in subj_theta_map.items():
        if isinstance(v, list):
            subj_theta_clean[k] = float(np.mean(v))
        else:
            subj_theta_clean[k] = float(v)

    items_df = pd.DataFrame(all_items_rows)
    print(f"\nTotal calibrated items: {len(items_df)}")

    # === Step 2: Fit Subject Metadata Regression Prior ===
    print("\n=== Step 2: Fitting Hierarchical Subject Metadata Ability Prior ===")
    X_subj = np.vstack([r["x_subj"] for r in subj_meta_rows])
    y_subj = np.array([r["theta_norm"] for r in subj_meta_rows], dtype=np.float32)
    # Ridge regression for standardized subject ability z-score
    lam_s = 15.0
    A_s = X_subj.T @ X_subj + lam_s * np.eye(X_subj.shape[1])
    A_s[0, 0] -= lam_s * 0.99
    w_subj = np.linalg.solve(A_s, X_subj.T @ y_subj).astype(np.float32)
    pred_subj = X_subj @ w_subj
    corr_subj = float(np.corrcoef(pred_subj, y_subj)[0, 1])
    print(f"  Subject metadata ability z-score correlation r = {corr_subj:.4f} (n={len(y_subj)} subject-benchmark pairs)")

    # === Step 3: Fit Explanatory IRT (LLTM) for Unseen Items ===
    print("\n=== Step 3: Extracting Features & Fitting Explanatory IRT (LLTM) ===")
    # Only train LLTM on reliably estimated items (n_subj >= 3)
    X_all = np.vstack([
        extract_item_features_vec(c, f)
        for c, f in zip(items_df["content"], items_df["item_features"])
    ])
    y_d = items_df["d"].values.astype(np.float32)
    y_a = items_df["a"].values.astype(np.float32)
    n_subjs = items_df["n_subj"].values.astype(np.float32)
    b_indices = items_df["b_idx"].values.astype(np.int32)

    rel_mask = n_subjs >= 3
    sample_w = np.sqrt(np.clip(n_subjs, 1.0, 50.0))

    # Evaluate 5-fold CV within suites AND Leave-One-Suite-Out (LOBO)
    rng = np.random.RandomState(42)
    folds = rng.randint(0, 5, size=len(items_df))
    oof_d = np.zeros(len(items_df), dtype=np.float32)
    lobo_d = np.zeros(len(items_df), dtype=np.float32)

    lam_lltm = 25.0
    D_dim = X_all.shape[1]
    reg_mat = lam_lltm * np.eye(D_dim, dtype=np.float32)
    reg_mat[0, 0] = 0.1

    for fold in range(5):
        tr = rel_mask & (folds != fold)
        va = (folds == fold)
        Xw = X_all[tr] * sample_w[tr, None]
        yw = y_d[tr] * sample_w[tr]
        w_f = np.linalg.solve(Xw.T @ Xw + reg_mat, Xw.T @ yw)
        oof_d[va] = X_all[va] @ w_f

    for b_i in range(len(BENCHES)):
        if n_subjs[b_indices == b_i].max() < 3:
            continue
        tr = rel_mask & (b_indices != b_i)
        va = (b_indices == b_i)
        # For LOBO, use higher regularization so only generalizable text/structural features fire
        reg_lobo = 80.0 * np.eye(D_dim, dtype=np.float32)
        reg_lobo[0, 0] = 0.1
        Xw = X_all[tr] * sample_w[tr, None]
        yw = y_d[tr] * sample_w[tr]
        w_b = np.linalg.solve(Xw.T @ Xw + reg_lobo, Xw.T @ yw)
        lobo_d[va] = X_all[va] @ w_b
        r_oof = float(np.corrcoef(oof_d[va], y_d[va])[0, 1])
        r_lobo = float(np.corrcoef(lobo_d[va], y_d[va])[0, 1])
        print(f"  Suite {BENCHES[b_i]:18s}: OOF difficulty r = {r_oof:+.4f} | LOBO (unseen suite) r = {r_lobo:+.4f}")

    # Fit full LLTM weights on all reliable items
    Xw = X_all[rel_mask] * sample_w[rel_mask, None]
    yw_d = y_d[rel_mask] * sample_w[rel_mask]
    w_lltm_d = np.linalg.solve(Xw.T @ Xw + reg_mat, Xw.T @ yw_d).astype(np.float32)

    yw_a = (y_a[rel_mask] - 1.0) * sample_w[rel_mask]
    w_lltm_a = np.linalg.solve(Xw.T @ Xw + 60.0 * np.eye(D_dim, dtype=np.float32), Xw.T @ yw_a).astype(np.float32)

    # Fit Domain Classifier (predicts suite index 0..5 from X_all)
    Y_dom = np.eye(len(BENCHES), dtype=np.float32)[b_indices]
    reg_dom = 15.0 * np.eye(D_dim, dtype=np.float32)
    W_dom = np.linalg.solve(X_all.T @ X_all + reg_dom, X_all.T @ Y_dom).astype(np.float32)
    dom_acc = float(np.mean(np.argmax(X_all @ W_dom, axis=1) == b_indices))
    print(f"  Domain classifier accuracy: {dom_acc * 100:.2f}%")

    # === Step 4: Build Compact Lookup Tables (Exact, Canonical, MinHash Signatures, Feature Table) ===
    print("\n=== Step 4: Building Multi-Tier Lookup Tables ===")
    # Deduplicate by canonical key (averaging d and a weighted by n_subj when duplicates exist within suite)
    canon_groups = {}
    for idx, row in items_df.iterrows():
        ck = row["cn_key"]
        ek = row["ex_key"]
        canon_groups.setdefault(ck, []).append((ek, row["d"], row["a"], row["b_idx"], row["n_subj"], row["content"], row["item_features"]))

    ex_keys, cn_keys, item_d, item_a, item_b, item_n = [], [], [], [], [], []
    sigs_list = []
    valid_list = []

    # Feature-level empirical difficulty lookup (for structured item_features like competition=..., paper=..., website=...)
    feat_stats = {}
    for _, row in items_df[items_df["n_subj"] >= 3].iterrows():
        f_str = row["item_features"].strip()
        if f_str and f_str.lower() not in ("", "none", "nan", "null"):
            feat_stats.setdefault(f_str, []).append((row["d"], row["b_idx"], row["n_subj"]))

    feat_keys = []
    feat_d = []
    feat_b = []
    feat_n = []
    for fk, vals in sorted(feat_stats.items()):
        ds = [v[0] for v in vals]
        bs = [v[1] for v in vals]
        ns = [v[2] for v in vals]
        feat_keys.append(fk)
        feat_d.append(float(np.mean(ds)))
        feat_b.append(int(bs[0]))
        feat_n.append(int(len(vals)))

    # Reliable items for MinHash LSH fuzzy table (only items with n_subj >= 3 -> ~5,385 items, super fast and compact!)
    fuzzy_sigs = []
    fuzzy_d = []
    fuzzy_a = []
    fuzzy_b = []
    fuzzy_n = []

    for _, row in items_df.iterrows():
        ek = row["ex_key"]
        ck = row["cn_key"]
        ex_keys.append(ek)
        cn_keys.append(ck)
        item_d.append(float(row["d"]))
        item_a.append(float(row["a"]))
        item_b.append(int(row["b_idx"]))
        item_n.append(int(row["n_subj"]))

        if row["n_subj"] >= 3:
            sh = shingle_set(row["content"])
            sig = minhash(sh)
            if sig is not None:
                fuzzy_sigs.append(sig)
                fuzzy_d.append(float(row["d"]))
                fuzzy_a.append(float(row["a"]))
                fuzzy_b.append(int(row["b_idx"]))
                fuzzy_n.append(int(row["n_subj"]))

    out_dir = ROOT / "my_sub7"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "model_weights_v7.npz"

    np.savez_compressed(
        weights_path,
        ex_keys=np.array(ex_keys),
        cn_keys=np.array(cn_keys),
        item_d=np.array(item_d, dtype=np.float32),
        item_a=np.array(item_a, dtype=np.float32),
        item_b=np.array(item_b, dtype=np.int16),
        item_n=np.array(item_n, dtype=np.int16),
        fuzzy_sigs=np.vstack(fuzzy_sigs).astype(np.uint32),
        fuzzy_d=np.array(fuzzy_d, dtype=np.float32),
        fuzzy_a=np.array(fuzzy_a, dtype=np.float32),
        fuzzy_b=np.array(fuzzy_b, dtype=np.int16),
        fuzzy_n=np.array(fuzzy_n, dtype=np.int16),
        feat_keys=np.array(feat_keys),
        feat_d=np.array(feat_d, dtype=np.float32),
        feat_b=np.array(feat_b, dtype=np.int16),
        feat_n=np.array(feat_n, dtype=np.int16),
        bench_m=np.array(bench_m, dtype=np.float32),
        bench_s=np.array(bench_s, dtype=np.float32),
        subj_keys=np.array(list(subj_theta_clean.keys())),
        subj_theta=np.array(list(subj_theta_clean.values()), dtype=np.float32),
        w_subj=w_subj,
        w_lltm_d=w_lltm_d,
        w_lltm_a=w_lltm_a,
        W_dom=W_dom,
        oof_d=oof_d,
        lobo_d=lobo_d,
    )
    print(f"Saved {weights_path} ({weights_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

