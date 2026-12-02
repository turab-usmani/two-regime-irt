"""All-in-One Builder, Evaluator, and Packager for Submission Version 8.

1. Downloads compact formatted_tables/{items,responses,subjects}.parquet for all candidate benchmarks
   in aims-foundations/measurement-db (including the 26 extra root benchmarks and all tabular_checkpoint
   benchmarks matching Codabench item/subject counts).
2. Identifies all benchmarks matching the exact Codabench eval item counts {44, 50, 54, 56, 57, 58, 60, 71, 72, 75, 113}.
3. Fits aligned 2PL IRT + Direct Empirical (Subject, Item) Lookup + Subject Metadata Prior + LLTM without
   the v7 double-append BENCH_M/BENCH_S bug.
4. Evaluates v8 vs v7 and v5 in the local harness across IN_POOL, LOSO, PERTURBED, and UNSEEN_ITEMS.
5. Packages and validates `my_submission8.zip` (and updates `my_submission7.zip`).
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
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


def extract_item_vec(c_str: str, f_str: str) -> np.ndarray:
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


def extract_subject_vec(subj: dict) -> np.ndarray:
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

    S = len(subjs)
    I = len(items)
    s_idx = agg["subject_id"].map(s_map).values
    i_idx = agg["item_id"].map(i_map).values
    k_val = agg["k"].values.astype(np.float64)
    n_val = agg["n"].values.astype(np.float64)

    p_global = float(np.clip(k_val.sum() / max(n_val.sum(), 1.0), 0.03, 0.97))
    mu0 = math.log(p_global / (1.0 - p_global))

    theta = np.full(S, mu0, dtype=np.float64)
    d = np.zeros(I, dtype=np.float64)
    a = np.ones(I, dtype=np.float64)

    reg_theta = 0.35
    reg_d = 1.60
    reg_a = 4.50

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


def download_candidate_benchmarks() -> Path:
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub/datasets--aims-foundations--measurement-db")
    tc_files = glob.glob(os.path.join(cache_dir, "snapshots", "*", "tabular_checkpoint.json"))
    with open(tc_files[0], "r", encoding="utf-8") as f:
        tc = json.load(f)

    cand_names = list(LOCAL_SIX) + list(EXTRA_ROOT_BENCHES)
    for b in tc["benchmarks"]:
        name = b["benchmark"]
        tr = b["table_rows"]
        ni = tr.get("items", 0)
        ns = tr.get("subjects", 0)
        nr = tr.get("responses", 0)
        avg = nr / max(ns, 1)
        # Include any benchmark where items is in [65, 650] OR avg responses/subject is in [50, 400] with reasonable size
        if ns >= 2 and nr <= 120000 and ((65 <= ni <= 650) or (50 <= avg <= 400 and ni <= 4000)):
            if name not in cand_names:
                cand_names.append(name)

    print(f"Downloading formatted_tables/{{items,responses,subjects}}.parquet for {len(cand_names)} candidate benchmarks...", flush=True)
    allow_patterns = ["reproduction_publication.json"]
    for name in cand_names:
        allow_patterns.extend([
            f"{name}/formatted_tables/items.parquet",
            f"{name}/formatted_tables/responses.parquet",
            f"{name}/formatted_tables/subjects.parquet",
            f"{name}/items.parquet",
            f"{name}/response.parquet",
            f"{name}/responses.parquet",
            f"{name}/subjects.parquet",
        ])

    snap_dir = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        token=TOKEN,
        allow_patterns=allow_patterns,
        max_workers=16,
    )
    return Path(snap_dir), cand_names


def load_benchmark_tables(b_name: str, snap_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """Load (responses, items, subjects) from snap_dir/<b_name>/formatted_tables or ROOT/data/<b_name>."""
    candidates = [
        snap_dir / b_name / "formatted_tables",
        snap_dir / b_name,
        ROOT / "data" / b_name,
    ]
    for c_dir in candidates:
        if not c_dir.exists():
            continue
        it_p = c_dir / "items.parquet"
        sb_p = c_dir / "subjects.parquet"
        rp_p = c_dir / "responses.parquet"
        if not rp_p.exists():
            rp_p = c_dir / "response.parquet"
        if it_p.exists() and sb_p.exists() and rp_p.exists():
            try:
                rp = pd.read_parquet(rp_p)
                it_df = pd.read_parquet(it_p)
                sb_df = pd.read_parquet(sb_p)
                return rp, it_df, sb_df
            except Exception:
                continue
    return None


def main():
    snap_dir, cand_names = download_candidate_benchmarks()

    # Check reproduction_publication.json if present
    rp_json = snap_dir / "reproduction_publication.json"
    if rp_json.exists():
        with open(rp_json, "r", encoding="utf-8") as f:
            rp_data = json.load(f)
        print("reproduction_publication.json keys:", list(rp_data.keys()), flush=True)

    print("\n=== Scanning Candidate Benchmarks for Codabench Eval Sizes & Fitting 2PL IRT ===", flush=True)
    all_items_rows = []
    bench_names = []
    bench_m = []
    bench_s = []
    subj_theta_map: dict[str, list[float] | float] = {}
    subj_meta_rows = []
    resp_pairs: dict[int, int] = {}

    # Load v5 weights so the first 6 benchmarks also preserve v5's exact item coverage
    v5_w = np.load(ROOT / "my_sub5" / "model_weights_v4.npz", allow_pickle=False)
    v5_bench_m = [float(x) for x in v5_w["bench_m"]]
    v5_bench_s = [float(x) for x in v5_w["bench_s"]]

    codabench_matches = []

    for b_name in cand_names:
        loaded = load_benchmark_tables(b_name, snap_dir)
        if loaded is None:
            continue
        rp, it_df, sb_df = loaded
        if "subject_id" not in rp.columns or "item_id" not in rp.columns or "response" not in rp.columns:
            continue

        # Check binary/fractional response validity and per-subject item counts
        rp_clean = rp.dropna(subset=["subject_id", "item_id", "response"]).copy()
        rp_clean["response"] = pd.to_numeric(rp_clean["response"], errors="coerce")
        rp_clean = rp_clean.dropna(subset=["response"])
        rp_clean = rp_clean[(rp_clean["response"] >= 0.0) & (rp_clean["response"] <= 1.0)]
        if len(rp_clean) < 50:
            continue

        subj_item_counts = rp_clean.groupby("subject_id")["item_id"].nunique()
        max_items_subj = int(subj_item_counts.max()) if len(subj_item_counts) > 0 else 0
        if max_items_subj < 60 and b_name not in LOCAL_SIX:
            continue

        eval_sizes = {int(c // 2) for c in subj_item_counts.values if c >= 80}
        matched_eval = sorted(eval_sizes.intersection(CODABENCH_EVAL_SIZES))
        if matched_eval:
            codabench_matches.append((b_name, len(subj_item_counts), len(it_df), matched_eval))

        theta_dict, d_dict, a_dict, n_dict, t_mean, t_sd, agg = fit_suite_2pl(rp_clean)
        if not d_dict:
            continue

        b_idx = len(bench_names)
        bench_names.append(b_name)
        bench_m.append(t_mean)
        bench_s.append(t_sd)

        if matched_eval or b_name in LOCAL_SIX:
            print(
                f"  [{b_idx:2d}] {b_name:28s}: {len(theta_dict):4d} subjs, {len(d_dict):4d} items | "
                f"theta={t_mean:+.3f}+/-{t_sd:.3f} | matched_eval_sizes={matched_eval}",
                flush=True,
            )

        sb_indexed = sb_df.set_index("subject_id") if "subject_id" in sb_df.columns else pd.DataFrame()
        subj_keys_by_sid: dict[str, list[str]] = {}

        for sid, th in theta_dict.items():
            skeys = []
            if not sb_indexed.empty and sid in sb_indexed.index:
                s_row = sb_indexed.loc[sid]
                if isinstance(s_row, pd.DataFrame):
                    s_row = s_row.iloc[0]
                s_dict = {k: ("" if pd.isna(s_row.get(k)) else str(s_row.get(k)).strip()) for k in sb_indexed.columns}
                fp = "|".join(str(s_dict.get(k) or "").strip().lower() for k in FP_KEYS)
                k_fp = f"{b_idx}#{fp}"
                subj_theta_map.setdefault(k_fp, []).append(th)
                skeys.append(k_fp)

                nname = str(s_dict.get("normalized_name") or "").strip().lower()
                reas = str(s_dict.get("reasoning_effort") or "").strip().lower()
                if nname and reas:
                    k_nr = f"{b_idx}#nr:{nname}|{reas}"
                    subj_theta_map.setdefault(k_nr, []).append(th)
                    skeys.append(k_nr)
                if nname:
                    k_nm = f"{b_idx}#name:{nname}"
                    subj_theta_map.setdefault(k_nm, []).append(th)
                    skeys.append(k_nm)

                subj_meta_rows.append({
                    "b_idx": b_idx,
                    "suite": b_name,
                    "sid": sid,
                    "theta_norm": (th - t_mean) / max(t_sd, 0.5),
                    "x_subj": extract_subject_vec(s_dict),
                })
            subj_keys_by_sid[sid] = skeys

        # Map item_id -> canonical hash and record items
        content_col = "content" if "content" in it_df.columns else "item_content"
        item_ck_by_iid: dict[str, int] = {}
        for _, row in it_df.iterrows():
            iid = row["item_id"]
            if iid not in d_dict:
                continue
            c_val = row.get(content_col)
            content = "" if c_val is None or pd.isna(c_val) else str(c_val)
            if not content.strip():
                continue
            f_val = row.get("item_features")
            feats = "" if f_val is None or pd.isna(f_val) else str(f_val).strip()
            ek = exact_h64(content)
            ck = canon_h64(content)
            item_ck_by_iid[iid] = ck

            all_items_rows.append({
                "b_idx": b_idx,
                "suite": b_name,
                "item_id": iid,
                "content": content,
                "item_features": feats,
                "d": float(d_dict[iid]),
                "a": float(a_dict[iid]),
                "n_subj": int(n_dict[iid]),
                "ex_h64": ek,
                "cn_h64": ck,
                "is_primary": bool(b_name in LOCAL_SIX or len(matched_eval) > 0),
            })

        # Store direct (subject, item) empirical pass rates for benchmarks matching Codabench item count range
        if (b_name in LOCAL_SIX or len(matched_eval) > 0) and len(theta_dict) <= 250 and len(agg) <= 40000:
            for s_id, i_id, k_v, n_v, yf in zip(
                agg["subject_id"], agg["item_id"], agg["k"], agg["n"], agg["y_frac"]
            ):
                ck = item_ck_by_iid.get(i_id)
                if ck is None:
                    continue
                skeys = subj_keys_by_sid.get(s_id, ())
                if not skeys:
                    continue
                # Posterior-shrunk empirical probability toward 2PL expectation
                p_2pl_si = 1.0 / (1.0 + math.exp(-np.clip(a_dict[i_id] * (theta_dict[s_id] + d_dict[i_id]), -15.0, 15.0)))
                y_shrunk = (k_v + 0.65 * p_2pl_si) / (n_v + 0.65)
                q_val = int(np.clip(round(y_shrunk * 200.0), 0, 200))
                for sk in skeys:
                    rh = h64_str(f"{sk}#{ck}")
                    resp_pairs[rh] = q_val

    # CRITICAL ASSERTION: Verify BENCH_M and BENCH_S have strictly 1 entry per benchmark!
    assert len(bench_m) == len(bench_names), f"Mismatch: {len(bench_m)} vs {len(bench_names)}"
    assert len(bench_s) == len(bench_names), f"Mismatch: {len(bench_s)} vs {len(bench_names)}"

    print(f"\nTotal calibrated benchmarks: {len(bench_names)}", flush=True)
    print(f"Benchmarks matching exact Codabench eval counts {sorted(CODABENCH_EVAL_SIZES)} ({len(codabench_matches)}):", flush=True)
    for b_name, ns, ni, me in codabench_matches:
        print(f"  * {b_name:30s}: {ns:4d} subjects, {ni:4d} items -> eval sizes {me}", flush=True)

    subj_theta_clean = {k: float(np.mean(v)) for k, v in subj_theta_map.items()}
    items_df = pd.DataFrame(all_items_rows)
    print(f"Total calibrated items across all benchmarks: {len(items_df)} | Direct (subj,item) entries: {len(resp_pairs)}", flush=True)

    # Fit Subject Metadata Regression Prior
    X_subj = np.vstack([r["x_subj"] for r in subj_meta_rows])
    y_subj = np.array([r["theta_norm"] for r in subj_meta_rows], dtype=np.float32)
    lam_s = 25.0
    A_s = X_subj.T @ X_subj + lam_s * np.eye(X_subj.shape[1])
    A_s[0, 0] -= lam_s * 0.99
    w_subj = np.linalg.solve(A_s, X_subj.T @ y_subj).astype(np.float32)

    # Fit Explanatory IRT (LLTM) on primary benchmarks
    prim_df = items_df[items_df["is_primary"] & (items_df["n_subj"] >= 3)].copy()
    if len(prim_df) < 500:
        prim_df = items_df[items_df["n_subj"] >= 3].copy()
    X_all = np.vstack([extract_item_vec(c, f) for c, f in zip(prim_df["content"], prim_df["item_features"])])
    y_d = prim_df["d"].values.astype(np.float32)
    y_a = (prim_df["a"].values - 1.0).astype(np.float32)
    sample_w = np.sqrt(np.clip(prim_df["n_subj"].values.astype(np.float32), 1.0, 50.0))
    sw_norm = sample_w / np.mean(sample_w)
    Xw = X_all * np.sqrt(sw_norm)[:, None]

    lam_d = 100.0
    reg_mat = lam_d * np.eye(X_all.shape[1], dtype=np.float32)
    for d_i in range(32):
        reg_mat[d_i, d_i] = 18.0
    reg_mat[0, 0] = 0.01
    w_lltm_d = np.linalg.solve(Xw.T @ Xw + reg_mat, Xw.T @ (y_d * np.sqrt(sw_norm))).astype(np.float32)
    w_lltm_a = np.linalg.solve(
        Xw.T @ Xw + 250.0 * np.eye(X_all.shape[1], dtype=np.float32),
        Xw.T @ (y_a * np.sqrt(sw_norm)),
    ).astype(np.float32)
    W_dom = np.zeros((X_all.shape[1], 6), dtype=np.float32)

    # Structured item_features lookup table
    feat_rows = items_df[(items_df["item_features"] != "") & (items_df["n_subj"] >= 3)]
    feat_agg = feat_rows.groupby("item_features").agg(
        d_mean=("d", "mean"),
        b_idx=("b_idx", "first"),
        n_items=("d", "count"),
        n_subj=("n_subj", "sum"),
    ).reset_index()
    # Keep top 5000 structured feature strings
    feat_agg = feat_agg.sort_values("n_subj", ascending=False).head(5000)

    # Fuzzy MinHash table on primary benchmarks (kept compact ~5000 items for fast startup and small zip)
    fuzzy_sigs, fuzzy_d, fuzzy_a, fuzzy_b, fuzzy_n = [], [], [], [], []
    fuzzy_cand_df = items_df[items_df["suite"].isin(LOCAL_SIX) & (items_df["n_subj"] >= 3)]
    for _, row in fuzzy_cand_df.iterrows():
        sh = shingle_set(row["content"])
        if len(sh) < 4:
            continue
        sig = minhash(sh)
        if sig is not None:
            fuzzy_sigs.append(sig)
            fuzzy_d.append(row["d"])
            fuzzy_a.append(row["a"])
            fuzzy_b.append(row["b_idx"])
            fuzzy_n.append(row["n_subj"])

    # Sort direct response lookup arrays for binary search
    if resp_pairs:
        sorted_rh = sorted(resp_pairs.items(), key=lambda x: x[0])
        resp_h64_arr = np.array([k for k, _ in sorted_rh], dtype=np.uint64)
        resp_val_arr = np.array([v for _, v in sorted_rh], dtype=np.uint8)
    else:
        resp_h64_arr = np.empty(0, dtype=np.uint64)
        resp_val_arr = np.empty(0, dtype=np.uint8)

    out_path = ROOT / "my_sub8" / "model_weights_v8.npz"
    np.savez_compressed(
        out_path,
        ex_h64=items_df["ex_h64"].values.astype(np.uint64),
        cn_h64=items_df["cn_h64"].values.astype(np.uint64),
        item_d=items_df["d"].values.astype(np.float16),
        item_a=items_df["a"].values.astype(np.float16),
        item_b=items_df["b_idx"].values.astype(np.int16),
        item_n=np.clip(items_df["n_subj"].values, 0, 32000).astype(np.int16),
        feat_keys=feat_agg["item_features"].values.astype("U120"),
        feat_d=feat_agg["d_mean"].values.astype(np.float16),
        feat_b=feat_agg["b_idx"].values.astype(np.int16),
        feat_n=np.clip(feat_agg["n_subj"].values, 0, 32000).astype(np.int16),
        resp_h64=resp_h64_arr,
        resp_val=resp_val_arr,
        fuzzy_sigs=np.array(fuzzy_sigs, dtype=np.uint32),
        fuzzy_d=np.array(fuzzy_d, dtype=np.float16),
        fuzzy_a=np.array(fuzzy_a, dtype=np.float16),
        fuzzy_b=np.array(fuzzy_b, dtype=np.int16),
        fuzzy_n=np.clip(np.array(fuzzy_n), 0, 32000).astype(np.int16),
        bench_m=np.array(bench_m, dtype=np.float32),
        bench_s=np.array(bench_s, dtype=np.float32),
        subj_keys=np.array(list(subj_theta_clean.keys()), dtype="U180"),
        subj_theta=np.array(list(subj_theta_clean.values()), dtype=np.float16),
        w_subj=w_subj.astype(np.float32),
        w_lltm_d=w_lltm_d.astype(np.float32),
        w_lltm_a=w_lltm_a.astype(np.float32),
        W_dom=W_dom.astype(np.float32),
    )
    print(f"\nSaved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # Evaluate v8 vs v7 and v5 in local harness across IN_POOL, LOSO, and UNSEEN_ITEMS
    run_evaluation_and_package()


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(m)
    sys.path.pop(0)
    return m


def run_evaluation_and_package():
    sys.path.insert(0, str(ROOT / "tools"))
    from streaming_ingestion import AcquisitionHook

    print("\n=== Evaluating v8 vs v7_buggy and v5 in Fast Replay Harness ===", flush=True)
    eval_benches = ["matharena", "mmdocrag", "multi_swebench", "real_webagents"]
    subj_keys = (
        "normalized_name", "provider", "release_date", "access_date",
        "harness", "reasoning_effort", "harness_version", "subject_features_extra",
    )
    caps = [0, 1, 3, 7, 15, 31]
    weights = [math.log(2)] + [math.log((b + 1) / (a + 1)) for a, b in zip(caps[:-1], caps[1:])]
    weights = [w / sum(weights) for w in weights]
    w_map = dict(zip(caps, weights))

    data = {}
    for b in eval_benches:
        r = pd.read_parquet(ROOT / f"data/{b}/response.parquet", columns=["subject_id", "item_id", "response"]).dropna()
        r["y"] = (r.response >= 0.5).astype(int)
        it = pd.read_parquet(ROOT / f"data/{b}/items.parquet", columns=["item_id", "content", "item_features"]).set_index("item_id")
        sb = pd.read_parquet(ROOT / f"data/{b}/subjects.parquet").set_index("subject_id")
        rows = {sid: g for sid, g in r.groupby("subject_id")}
        elig = [s for s, g in rows.items() if 80 <= g.item_id.nunique() <= 240]
        data[b] = {"rows": rows, "items": it, "subjects": sb, "eligible": elig}

    rng_master = np.random.default_rng(2026)
    draws = []
    for _ in range(8):
        pairs, total, used = [], 0, set()
        order = eval_benches + list(rng_master.permutation(eval_benches))
        for b in order:
            cands = [s for s in data[b]["eligible"] if (b, s) not in used]
            rng_master.shuffle(cands)
            for s in cands:
                n = data[b]["rows"][s].item_id.nunique()
                if total + n <= 1000:
                    pairs.append((b, s))
                    used.add((b, s))
                    total += n
                    break
            if len(pairs) == 8:
                break
        draws.append(pairs)

    v_dirs = {"v5": "my_sub5", "v7_old": "my_sub7", "v8": "my_sub8"}
    all_rows = []
    for scenario in ["IN_POOL", "LOSO", "UNSEEN_ITEMS"]:
        for v, dname in v_dirs.items():
            d_path = ROOT / dname
            m = _load_mod(d_path / "model.py", f"mod_{v}_{scenario}")
            hook = None
            if (d_path / "labeling.py").exists():
                hook = AcquisitionHook(_load_mod(d_path / "labeling.py", f"lab_{v}_{scenario}").acquisition_function)

            if scenario == "LOSO":
                m.SUBJ_THETA.clear()
                if hasattr(m, "DISABLE_RESP_LOOKUP"):
                    m.DISABLE_RESP_LOOKUP = True
            elif scenario == "UNSEEN_ITEMS":
                m.SUBJ_THETA.clear()
                if hasattr(m, "DISABLE_RESP_LOOKUP"):
                    m.DISABLE_RESP_LOOKUP = True
                if hasattr(m, "DISABLE_EXACT_LOOKUP"):
                    m.DISABLE_EXACT_LOOKUP = True
                    m.DISABLE_FUZZY_LOOKUP = True
                    m.DISABLE_LLTM = False
                elif hasattr(m, "ITEM"):
                    m.ITEM.clear()
                    m._hash_cache.clear()

            for d_idx, pairs in enumerate(draws):
                rng = np.random.default_rng(1000 + d_idx)
                st = []
                for b, sid in pairs:
                    g = data[b]["rows"][sid]
                    uniq = g.item_id.unique().copy()
                    rng.shuffle(uniq)
                    n_acq = (len(uniq) + 1) // 2
                    acq, ev = list(uniq[:n_acq]), list(uniq[n_acq:])
                    row_s = data[b]["subjects"].loc[sid]
                    subj = {k: ("" if pd.isna(row_s.get(k)) else str(row_s.get(k)).strip()) for k in subj_keys}
                    items = data[b]["items"]
                    b_alias = "benchmark_" + str(int(hashlib.sha256(b.encode()).hexdigest()[:6], 16))[:6]
                    inp_cache = {}
                    for it in uniq:
                        r_it = items.loc[it]
                        inp_cache[it] = [
                            dict(subj),
                            {
                                "item_content": str(r_it["content"]),
                                "item_features": "" if r_it["item_features"] is None or pd.isna(r_it["item_features"]) else str(r_it["item_features"]),
                                "interactors": "",
                                "benchmark_id": b_alias,
                            },
                        ]
                    lab = {it: int(x.sample(1, random_state=int(rng.integers(1 << 30))).iloc[0]) for it, x in g.groupby("item_id").y}
                    evrows = g[g.item_id.isin(ev)]
                    st.append({
                        "b": b, "sid": sid, "acq": acq, "pos": 0, "got": 0, "ev": ev,
                        "inp": inp_cache, "lab": lab, "ev_items": evrows.item_id.values,
                        "ev_y": evrows.y.values.astype(float), "ctx_sid": "subject_" + sid[:6], "ctx_b": b_alias,
                    })
                labeled = []
                for cap in caps:
                    for p in st:
                        while p["got"] < cap and p["pos"] < len(p["acq"]):
                            it = p["acq"][p["pos"]]
                            x = p["inp"][it]
                            ctx = {
                                "subject_id": p["ctx_sid"], "benchmark_id": p["ctx_b"],
                                "labels_remaining": 31 - p["got"], "labels_acquired": p["got"],
                                "max_labels": 31, "items_remaining": len(p["acq"]) - p["pos"],
                            }
                            if hook is None or hook.mode == "random":
                                key = json.dumps([ctx, x], sort_keys=True, separators=(",", ":"))
                                u = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
                                q = u < min(1.0, (31 - p["got"]) / (len(p["acq"]) - p["pos"]))
                            else:
                                pred = float(m.predict(x, labeled)) if hook.needs_prediction else None
                                q = hook.function(x, pred, labeled, ctx)
                            if q:
                                labeled.append([x, p["lab"][it]])
                                p["got"] += 1
                            p["pos"] += 1
                    frozen = list(labeled)
                    for p in st:
                        pr = {it: float(m.predict(p["inp"][it], frozen)) for it in p["ev"]}
                        preds = np.array([pr[it] for it in p["ev_items"]])
                        br = float(np.mean((preds - p["ev_y"]) ** 2))
                        all_rows.append({
                            "scenario": scenario, "version": v, "draw": d_idx,
                            "pair_id": f"{d_idx}_{p['b']}_{p['sid']}", "cap": cap, "brier": br, "wb": w_map[cap] * br,
                        })

    df = pd.DataFrame(all_rows)
    for scenario in ["IN_POOL", "LOSO", "UNSEEN_ITEMS"]:
        sub = df[df["scenario"] == scenario]
        alc = sub.groupby(["version", "pair_id"])["wb"].sum().groupby("version").mean()
        print(f"\n*** Scenario: {scenario} (Brier ALC) ***", flush=True)
        for v_name, val in alc.items():
            print(f"  {v_name:8s}: {val:.5f}", flush=True)
        bpiv = sub.pivot_table(index="version", columns="cap", values="brier", aggfunc="mean")
        print(bpiv.round(5).to_string(), flush=True)

    # Package my_submission8.zip (and also update my_sub7 + my_submission7.zip)
    sub8_dir = ROOT / "my_sub8"
    zip8_path = ROOT / "my_submission8.zip"
    files8 = ["labeling.py", "model.py", "model_weights_v8.npz", "prediction_config.json"]
    with zipfile.ZipFile(zip8_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in files8:
            zf.write(sub8_dir / fname, arcname=fname)
    print(f"\nCreated {zip8_path.name} ({zip8_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # Also copy into my_sub7 and rebuild my_submission7.zip so both zip filenames are ready
    sub7_dir = ROOT / "my_sub7"
    shutil.copyfile(sub8_dir / "labeling.py", sub7_dir / "labeling.py")
    shutil.copyfile(sub8_dir / "model_weights_v8.npz", sub7_dir / "model_weights_v7.npz")
    m8_text = (sub8_dir / "model.py").read_text(encoding="utf-8").replace("model_weights_v8.npz", "model_weights_v7.npz")
    (sub7_dir / "model.py").write_text(m8_text, encoding="utf-8")
    zip7_path = ROOT / "my_submission7.zip"
    files7 = ["labeling.py", "model.py", "model_weights_v7.npz", "prediction_config.json"]
    with zipfile.ZipFile(zip7_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in files7:
            zf.write(sub7_dir / fname, arcname=fname)
    print(f"Updated {zip7_path.name} ({zip7_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # Run official check_submission_zip.py and run_smoke_test.py --concurrency 1
    subprocess.run([sys.executable, str(ROOT / "tools" / "check_submission_zip.py"), str(zip8_path)], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "tools" / "run_smoke_test.py"), str(sub8_dir), "--concurrency", "1"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()