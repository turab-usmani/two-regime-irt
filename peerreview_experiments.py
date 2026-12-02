"""Comprehensive peer-review audit and new controlled experiments.

Runs:
1. Exact weight-archive audit (orig_sub7 vs orig_sub8 / my_sub7).
2. Standard baselines (Empirical Mean, Official Beta-Binomial running_mean) + orig_v7 + v8 on the 47-pair benchmark.
3. Acquisition policy ablation (uncertainty-weighted active vs uniform random) with fixed predictor, reporting B0..B31.
4. Clean UNSEEN_ITEMS LLTM isolation (separating Regime A keyword routing from Regime B LLTM).
5. True Refitted LOBO (excluding held-out benchmark completely from 2PL, LLTM, subject prior, LSH, FEAT_TABLE)
   tested BOTH with shipped keyword routing ON and with STRICT_LOBO=True.
6. True Refitted LOSO (excluding held-out subject from 2PL item calibration).
7. Pair-clustered bootstrap CIs (34 unique pairs) alongside episode-level bootstrap (47 episodes) and per-benchmark breakdown.
8. Exact 10-bin Murphy decomposition including the within-bin residual term.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PEER_DIR = Path(__file__).resolve().parent
ROOT = PEER_DIR / "starting_kit"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "analysis"))

from streaming_ingestion import AcquisitionHook
import build_v8_all as b8

CAPS = [0, 1, 3, 7, 15, 31]
W = [0.1, 0.2, 0.2, 0.2, 0.2, 0.1]
W_ARR = np.array(W, dtype=np.float64)
SUBJ_KEYS = (
    "normalized_name",
    "provider",
    "release_date",
    "access_date",
    "harness",
    "reasoning_effort",
    "harness_version",
    "subject_features_extra",
)
LOCAL_SIX = ["matharena", "mmdocrag", "multi_swebench", "real_webagents", "researchcodebench", "swe_rebench"]
EVAL_BENCHES = ["matharena", "mmdocrag", "multi_swebench", "real_webagents"]


def alias(b: str) -> str:
    return "benchmark_" + str(int(hashlib.sha256(b.encode()).hexdigest()[:6], 16))[:6]


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(m)
    sys.path.pop(0)
    return m


def load_bench(b: str):
    r = pd.read_parquet(ROOT / f"data/{b}/response.parquet", columns=["subject_id", "item_id", "response"]).dropna()
    r["y"] = (r.response >= 0.5).astype(int)
    it = pd.read_parquet(ROOT / f"data/{b}/items.parquet", columns=["item_id", "content", "item_features"]).set_index("item_id")
    sb = pd.read_parquet(ROOT / f"data/{b}/subjects.parquet").set_index("subject_id")
    rows = {sid: g for sid, g in r.groupby("subject_id")}
    elig = [s for s, g in rows.items() if 80 <= g.item_id.nunique() <= 240]
    return {"raw_r": r, "rows": rows, "items": it, "subjects": sb, "eligible": elig}


def make_draws(data, n_draws: int = 8, seed: int = 2026):
    rng_master = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        pairs, total, used = [], 0, set()
        order = EVAL_BENCHES + list(rng_master.permutation(EVAL_BENCHES))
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
    return draws


def murphy_exact(preds: np.ndarray, y: np.ndarray, n_bins: int = 10):
    y = np.asarray(y, dtype=float)
    preds = np.asarray(preds, dtype=float)
    N = len(y)
    if N == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    y_bar = float(np.mean(y))
    unc = y_bar * (1.0 - y_bar)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(preds, bins) - 1, 0, n_bins - 1)
    rel = 0.0
    res = 0.0
    for k in range(n_bins):
        mask = bin_idx == k
        n_k = int(np.sum(mask))
        if n_k > 0:
            p_k = float(np.mean(preds[mask]))
            y_k = float(np.mean(y[mask]))
            rel += (n_k / N) * ((p_k - y_k) ** 2)
            res += (n_k / N) * ((y_k - y_bar) ** 2)
    brier = float(np.mean((preds - y) ** 2))
    within_bin = brier - (rel - res + unc)
    return brier, unc, rel, res, within_bin


def perturb_text(text: str, mode: int) -> str:
    if mode == 2:
        return "Solve the following benchmark task carefully:\n\n" + text + "\n\nProvide your final answer."
    return text


def audit_weights():
    out = {}
    for label, p in [
        ("orig_v7", PEER_DIR / "orig_sub7" / "model_weights_v7.npz"),
        ("v8_submitted", PEER_DIR / "orig_sub8" / "model_weights_v8.npz"),
        ("my_sub7_disk", ROOT / "my_sub7" / "model_weights_v7.npz"),
    ]:
        with np.load(p, allow_pickle=False) as w:
            item_n = w["item_n"]
            item_d = w["item_d"]
            item_a = w["item_a"]
            item_b = w["item_b"]
            sk = [str(x) for x in w["subj_keys"].tolist()]
            n_fp = sum(("#nr:" not in x and "#name:" not in x) for x in sk)
            n_nr = sum("#nr:" in x for x in sk)
            n_nm = sum("#name:" in x for x in sk)
            w_dom = w["W_dom"]
            out[label] = {
                "file_bytes": int(p.stat().st_size),
                "n_suites": int(len(w["bench_m"])),
                "n_unique_item_b": int(len(np.unique(item_b))),
                "n_items_total": int(len(item_n)),
                "n_items_ge2": int((item_n >= 2).sum()),
                "n_items_eq1": int((item_n == 1).sum()),
                "n_items_ge3": int((item_n >= 3).sum()),
                "item_n_min": int(item_n.min()),
                "item_n_max": int(item_n.max()),
                "item_d_min": float(item_d.min()),
                "item_d_max": float(item_d.max()),
                "item_d_gt_4p5": int((np.abs(item_d) > 4.5).sum()),
                "item_a_min": float(item_a.min()),
                "item_a_max": float(item_a.max()),
                "subj_keys_total": len(sk),
                "subj_full_fp": n_fp,
                "subj_nr_aliases": n_nr,
                "subj_name_aliases": n_nm,
                "subj_total_aliases": n_nr + n_nm,
                "resp_h64_len": int(len(w["resp_h64"])) if "resp_h64" in w else 0,
                "fuzzy_sigs_shape": list(w["fuzzy_sigs"].shape) if "fuzzy_sigs" in w else [],
                "feat_keys_len": int(len(w["feat_keys"])) if "feat_keys" in w else 0,
                "W_dom_shape": list(w_dom.shape),
                "W_dom_max_abs": float(np.max(np.abs(w_dom))),
                "bench_m_first6": [round(float(x), 4) for x in w["bench_m"][:6]],
                "bench_s_first6": [round(float(x), 4) for x in w["bench_s"][:6]],
            }
    return out


def summarize_rows(all_rows: list[dict], seed: int = 20261107):
    df = pd.DataFrame(all_rows)
    w_map = dict(zip(CAPS, W))
    df["w"] = df["cap"].map(w_map)
    df["wb"] = df["w"] * df["brier"]
    df["w_rel"] = df["w"] * df["rel"]
    df["w_res"] = df["w"] * df["res"]
    df["w_unc"] = df["w"] * df["unc"]
    df["w_bin"] = df["w"] * df["within_bin"]

    pair_df = df.groupby(["pair_id", "b", "sid"], sort=False)[["wb", "w_rel", "w_res", "w_unc", "w_bin"]].sum().reset_index()
    ep_alcs = pair_df["wb"].values
    n_ep = len(ep_alcs)

    # Episode-level bootstrap (47 episodes)
    rng = np.random.default_rng(seed)
    idx_ep = rng.integers(0, n_ep, size=(10000, n_ep))
    bs_ep = ep_alcs[idx_ep].mean(axis=1)

    # Pair-clustered bootstrap (34 unique (b, sid) pairs)
    pair_df["u_pair"] = pair_df["b"] + "::" + pair_df["sid"]
    u_groups = [g["wb"].values for _, g in pair_df.groupby("u_pair", sort=False)]
    n_u = len(u_groups)
    rng_c = np.random.default_rng(seed)
    bs_cl = np.empty(10000, dtype=np.float64)
    for t in range(10000):
        picks = rng_c.integers(0, n_u, size=n_u)
        vals = np.concatenate([u_groups[i] for i in picks])
        bs_cl[t] = vals.mean()

    by_cap = {str(c): float(df[df["cap"] == c]["brier"].mean()) for c in CAPS}
    murphy_by_cap = {}
    for c in CAPS:
        sc = df[df["cap"] == c]
        murphy_by_cap[str(c)] = {
            "rel": float(sc["rel"].mean()),
            "res": float(sc["res"].mean()),
            "unc": float(sc["unc"].mean()),
            "within_bin": float(sc["within_bin"].mean()),
            "brier": float(sc["brier"].mean()),
        }
    by_bench = {
        str(b): {
            "n_episodes": int(len(g)),
            "n_unique_pairs": int(g["sid"].nunique()),
            "alc_brier": float(g["wb"].mean()),
        }
        for b, g in pair_df.groupby("b")
    }
    return {
        "n_episodes": int(n_ep),
        "n_unique_pairs": int(n_u),
        "alc_brier": float(np.mean(ep_alcs)),
        "ep_se": float(np.std(bs_ep, ddof=1)),
        "ep_ci95": [float(np.percentile(bs_ep, 2.5)), float(np.percentile(bs_ep, 97.5))],
        "cluster_se": float(np.std(bs_cl, ddof=1)),
        "cluster_ci95": [float(np.percentile(bs_cl, 2.5)), float(np.percentile(bs_cl, 97.5))],
        "briers_by_cap": by_cap,
        "murphy_by_cap": murphy_by_cap,
        "murphy_alc": {
            "rel": float(pair_df["w_rel"].mean()),
            "res": float(pair_df["w_res"].mean()),
            "unc": float(pair_df["w_unc"].mean()),
            "within_bin": float(pair_df["w_bin"].mean()),
            "brier": float(pair_df["wb"].mean()),
        },
        "by_bench": by_bench,
        "ep_alcs": ep_alcs.tolist(),
        "ep_u_pairs": pair_df["u_pair"].tolist(),
        "by_cap_ep": {str(c): df[df["cap"] == c].groupby("pair_id", sort=False)["brier"].mean().values.tolist() for c in CAPS},
    }


def paired_cluster_diff(alcs_a, alcs_b, u_pairs, seed: int = 20261107):
    diff = np.asarray(alcs_a, dtype=np.float64) - np.asarray(alcs_b, dtype=np.float64)
    df_tmp = pd.DataFrame({"u": u_pairs, "d": diff})
    groups = [g["d"].values for _, g in df_tmp.groupby("u", sort=False)]
    n_u = len(groups)
    rng = np.random.default_rng(seed)
    bs = np.empty(10000, dtype=np.float64)
    for t in range(10000):
        picks = rng.integers(0, n_u, size=n_u)
        bs[t] = np.concatenate([groups[i] for i in picks]).mean()
    return {
        "mean_diff": float(np.mean(diff)),
        "cluster_se": float(np.std(bs, ddof=1)),
        "cluster_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
    }


def eval_predictor_on_draws(predict_fn, hook, data, draws, scenario: str = "NORMAL"):
    all_rows = []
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
            subj = {k: ("" if pd.isna(row_s.get(k)) else str(row_s.get(k)).strip()) for k in SUBJ_KEYS}
            items = data[b]["items"]
            b_alias = alias(b)
            inp_cache = {}
            for it in uniq:
                r_it = items.loc[it]
                c_raw = str(r_it["content"])
                c_text = perturb_text(c_raw, 2) if scenario == "PERTURBED" else c_raw
                inp_cache[it] = [
                    dict(subj),
                    {
                        "item_content": c_text,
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
                "ev_y": evrows.y.values.astype(float), "ctx_sid": "subject_" + str(sid)[:6], "ctx_b": b_alias,
            })

        labeled = []
        for cap in CAPS:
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
                        pred = float(predict_fn(x, labeled)) if hook.needs_prediction else None
                        q = hook.function(x, pred, labeled, ctx)
                    if q:
                        labeled.append([x, p["lab"][it]])
                        p["got"] += 1
                    p["pos"] += 1
            frozen = list(labeled)
            for p in st:
                pr = {it: float(predict_fn(p["inp"][it], frozen)) for it in p["ev"]}
                preds = np.array([pr[it] for it in p["ev_items"]])
                br, unc, rel, res, wbin = murphy_exact(preds, p["ev_y"])
                all_rows.append({
                    "draw": d_idx,
                    "pair_id": f"{d_idx}_{p['b']}_{p['sid']}",
                    "b": p["b"],
                    "sid": str(p["sid"]),
                    "cap": cap,
                    "brier": br,
                    "rel": rel,
                    "res": res,
                    "unc": unc,
                    "within_bin": wbin,
                })
    return summarize_rows(all_rows)


def empirical_mean_predict(inp, labeled=None):
    s, it = inp
    b = it.get("benchmark_id", "")
    k = n = 0
    for (hs, hi), y in labeled or ():
        if hi.get("benchmark_id", "") == b and all(hs.get(x, "") == s.get(x, "") for x in SUBJ_KEYS):
            k += float(y)
            n += 1
    return 0.5 if n == 0 else k / n


def laplace_empirical_predict(inp, labeled=None):
    s, it = inp
    b = it.get("benchmark_id", "")
    k = n = 0
    for (hs, hi), y in labeled or ():
        if hi.get("benchmark_id", "") == b and all(hs.get(x, "") == s.get(x, "") for x in SUBJ_KEYS):
            k += float(y)
            n += 1
    return (k + 1.0) / (n + 2.0)


def fit_v8_weights_on_suites(data_all: dict, train_suites: list[str], out_npz: Path):
    """Refit the exact v8 offline calibration pipeline on a given subset of suites (zero leakage from held-out suite)."""
    bench_names, bench_m, bench_s = [], [], []
    subj_theta_map: dict[str, list[float]] = {}
    subj_meta_rows = []
    all_items_rows = []

    for b_name in train_suites:
        rp_clean = data_all[b_name]["raw_r"][["subject_id", "item_id", "response"]].copy()
        it_df = data_all[b_name]["items"].reset_index()
        sb_indexed = data_all[b_name]["subjects"]

        theta_dict, d_dict, a_dict, n_dict, t_mean, t_sd, _ = b8.fit_suite_2pl(rp_clean)
        if not d_dict:
            continue
        b_idx = len(bench_names)
        bench_names.append(b_name)
        bench_m.append(t_mean)
        bench_s.append(t_sd)

        for sid, th in theta_dict.items():
            if sid in sb_indexed.index:
                s_row = sb_indexed.loc[sid]
                if isinstance(s_row, pd.DataFrame):
                    s_row = s_row.iloc[0]
                s_dict = {k: ("" if pd.isna(s_row.get(k)) else str(s_row.get(k)).strip()) for k in sb_indexed.columns}
                fp = "|".join(str(s_dict.get(k) or "").strip().lower() for k in b8.FP_KEYS)
                subj_theta_map.setdefault(f"{b_idx}#{fp}", []).append(th)
                nname = str(s_dict.get("normalized_name") or "").strip().lower()
                reas = str(s_dict.get("reasoning_effort") or "").strip().lower()
                if nname and reas:
                    subj_theta_map.setdefault(f"{b_idx}#nr:{nname}|{reas}", []).append(th)
                if nname:
                    subj_theta_map.setdefault(f"{b_idx}#name:{nname}", []).append(th)
                subj_meta_rows.append({
                    "theta_norm": (th - t_mean) / max(t_sd, 0.5),
                    "x_subj": b8.extract_subject_vec(s_dict),
                })

        for _, row in it_df.iterrows():
            iid = row["item_id"]
            if iid not in d_dict:
                continue
            content = "" if row.get("content") is None or pd.isna(row.get("content")) else str(row.get("content"))
            if not content.strip():
                continue
            feats = "" if row.get("item_features") is None or pd.isna(row.get("item_features")) else str(row.get("item_features")).strip()
            all_items_rows.append({
                "b_idx": b_idx,
                "suite": b_name,
                "content": content,
                "item_features": feats,
                "d": float(d_dict[iid]),
                "a": float(a_dict[iid]),
                "n_subj": int(n_dict[iid]),
                "ex_h64": b8.exact_h64(content),
                "cn_h64": b8.canon_h64(content),
            })

    subj_theta_clean = {k: float(np.mean(v)) for k, v in subj_theta_map.items()}
    items_df = pd.DataFrame(all_items_rows)

    X_subj = np.vstack([r["x_subj"] for r in subj_meta_rows])
    y_subj = np.array([r["theta_norm"] for r in subj_meta_rows], dtype=np.float32)
    lam_s = 25.0
    A_s = X_subj.T @ X_subj + lam_s * np.eye(X_subj.shape[1])
    A_s[0, 0] -= lam_s * 0.99
    w_subj = np.linalg.solve(A_s, X_subj.T @ y_subj).astype(np.float32)

    prim_df = items_df[items_df["n_subj"] >= 3].copy()
    X_all = np.vstack([b8.extract_item_vec(c, f) for c, f in zip(prim_df["content"], prim_df["item_features"])])
    y_d = prim_df["d"].values.astype(np.float32)
    y_a = (prim_df["a"].values - 1.0).astype(np.float32)
    sample_w = np.sqrt(np.clip(prim_df["n_subj"].values.astype(np.float32), 1.0, 50.0))
    sw_norm = sample_w / np.mean(sample_w)
    Xw = X_all * np.sqrt(sw_norm)[:, None]
    reg_mat = 100.0 * np.eye(X_all.shape[1], dtype=np.float32)
    for d_i in range(32):
        reg_mat[d_i, d_i] = 18.0
    reg_mat[0, 0] = 0.01
    w_lltm_d = np.linalg.solve(Xw.T @ Xw + reg_mat, Xw.T @ (y_d * np.sqrt(sw_norm))).astype(np.float32)
    w_lltm_a = np.linalg.solve(Xw.T @ Xw + 250.0 * np.eye(X_all.shape[1], dtype=np.float32), Xw.T @ (y_a * np.sqrt(sw_norm))).astype(np.float32)
    W_dom = np.zeros((X_all.shape[1], len(bench_names)), dtype=np.float32)

    feat_rows = items_df[(items_df["item_features"] != "") & (items_df["n_subj"] >= 3)]
    feat_agg = feat_rows.groupby("item_features").agg(
        d_mean=("d", "mean"), b_idx=("b_idx", "first"), n_subj=("n_subj", "sum")
    ).reset_index().sort_values("n_subj", ascending=False).head(5000)

    fuzzy_sigs, fuzzy_d, fuzzy_a, fuzzy_b, fuzzy_n = [], [], [], [], []
    for _, row in prim_df.iterrows():
        sh = b8.shingle_set(row["content"])
        if len(sh) < 4:
            continue
        sig = b8.minhash(sh)
        if sig is not None:
            fuzzy_sigs.append(sig)
            fuzzy_d.append(row["d"])
            fuzzy_a.append(row["a"])
            fuzzy_b.append(row["b_idx"])
            fuzzy_n.append(row["n_subj"])

    np.savez_compressed(
        out_npz,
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
        resp_h64=np.empty(0, dtype=np.uint64),
        resp_val=np.empty(0, dtype=np.uint8),
        fuzzy_sigs=np.array(fuzzy_sigs, dtype=np.uint32),
        fuzzy_d=np.array(fuzzy_d, dtype=np.float16),
        fuzzy_a=np.array(fuzzy_a, dtype=np.float16),
        fuzzy_b=np.array(fuzzy_b, dtype=np.int16),
        fuzzy_n=np.clip(np.array(fuzzy_n), 0, 32000).astype(np.int16),
        bench_m=np.array(bench_m, dtype=np.float32),
        bench_s=np.array(bench_s, dtype=np.float32),
        subj_keys=np.array(list(subj_theta_clean.keys()), dtype="U180"),
        subj_theta=np.array(list(subj_theta_clean.values()), dtype=np.float16),
        w_subj=w_subj,
        w_lltm_d=w_lltm_d,
        w_lltm_a=w_lltm_a,
        W_dom=W_dom,
    )


def run_true_refit_lobo(data_all, draws):
    """True Refitted LOBO: for each held-out benchmark b in EVAL_BENCHES, train on the other 5 local suites only."""
    tmp_dir = PEER_DIR / "_tmp_refit"
    tmp_dir.mkdir(exist_ok=True)
    refit_paths = {}
    for held_b in EVAL_BENCHES:
        train_suites = [s for s in LOCAL_SIX if s != held_b]
        npz_p = tmp_dir / f"lobo_excl_{held_b}.npz"
        print(f"  Refitting LOBO excluding {held_b} (train={train_suites}) ...", flush=True)
        fit_v8_weights_on_suites(data_all, train_suites, npz_p)
        refit_paths[held_b] = npz_p

    results = {}
    for mode_name, strict_flag in [("refit_lobo_shipped_path", False), ("refit_lobo_strict_regimeB", True)]:
        all_rows = []
        mods = {}
        hooks = {}
        for held_b in EVAL_BENCHES:
            m = load_mod(ROOT / "my_sub8" / "model.py", f"m_lobo_{mode_name}_{held_b}")
            m._item_cache.clear()
            m._load_weights(refit_paths[held_b])
            m.STRICT_LOBO = strict_flag
            m.DISABLE_RESP_LOOKUP = True
            mods[held_b] = m
            lab_m = load_mod(ROOT / "my_sub8" / "labeling.py", f"l_lobo_{mode_name}_{held_b}")
            hooks[held_b] = AcquisitionHook(lab_m.acquisition_function)

        for d_idx, pairs in enumerate(draws):
            rng = np.random.default_rng(1000 + d_idx)
            st = []
            for b, sid in pairs:
                g = data_all[b]["rows"][sid]
                uniq = g.item_id.unique().copy()
                rng.shuffle(uniq)
                n_acq = (len(uniq) + 1) // 2
                acq, ev = list(uniq[:n_acq]), list(uniq[n_acq:])
                row_s = data_all[b]["subjects"].loc[sid]
                subj = {k: ("" if pd.isna(row_s.get(k)) else str(row_s.get(k)).strip()) for k in SUBJ_KEYS}
                items = data_all[b]["items"]
                b_alias = alias(b)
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
                    "ev_y": evrows.y.values.astype(float), "ctx_sid": "subject_" + str(sid)[:6], "ctx_b": b_alias,
                })

            labeled = []
            for cap in CAPS:
                for p in st:
                    m = mods[p["b"]]
                    hook = hooks[p["b"]]
                    while p["got"] < cap and p["pos"] < len(p["acq"]):
                        it = p["acq"][p["pos"]]
                        x = p["inp"][it]
                        ctx = {
                            "subject_id": p["ctx_sid"], "benchmark_id": p["ctx_b"],
                            "labels_remaining": 31 - p["got"], "labels_acquired": p["got"],
                            "max_labels": 31, "items_remaining": len(p["acq"]) - p["pos"],
                        }
                        pred = float(m.predict(x, labeled)) if hook.needs_prediction else None
                        if hook.function(x, pred, labeled, ctx):
                            labeled.append([x, p["lab"][it]])
                            p["got"] += 1
                        p["pos"] += 1
                frozen = list(labeled)
                for p in st:
                    m = mods[p["b"]]
                    pr = {it: float(m.predict(p["inp"][it], frozen)) for it in p["ev"]}
                    preds = np.array([pr[it] for it in p["ev_items"]])
                    br, unc, rel, res, wbin = murphy_exact(preds, p["ev_y"])
                    all_rows.append({
                        "draw": d_idx, "pair_id": f"{d_idx}_{p['b']}_{p['sid']}",
                        "b": p["b"], "sid": str(p["sid"]), "cap": cap,
                        "brier": br, "rel": rel, "res": res, "unc": unc, "within_bin": wbin,
                    })
        results[mode_name] = summarize_rows(all_rows)
    return results


def run_true_refit_loso(data_all, draws):
    """True Refitted LOSO: for each unique (b, sid) pair in draws, refit suite b's 2PL excluding sid completely."""
    unique_pairs = sorted({(b, sid) for d in draws for b, sid in d})
    print(f"  Refitting 2PL per unique pair for True LOSO ({len(unique_pairs)} pairs) ...", flush=True)
    pair_params = {}
    for b, sid in unique_pairs:
        rp_excl = data_all[b]["raw_r"]
        rp_excl = rp_excl[rp_excl["subject_id"] != sid][["subject_id", "item_id", "response"]].copy()
        _, d_dict, a_dict, n_dict, t_mean, t_sd, _ = b8.fit_suite_2pl(rp_excl)
        it_df = data_all[b]["items"]
        ex_map, cn_map = {}, {}
        for iid, d_v in d_dict.items():
            if iid not in it_df.index:
                continue
            c = it_df.loc[iid, "content"]
            content = "" if c is None or pd.isna(c) else str(c)
            if not content.strip():
                continue
            rec = (float(d_v), float(a_dict[iid]), 0, int(n_dict[iid]))
            ex_map[b8.exact_h64(content)] = rec
            cn_map[b8.canon_h64(content)] = rec
        pair_params[(b, sid)] = (ex_map, cn_map, float(t_mean), float(t_sd))

    m = load_mod(ROOT / "my_sub8" / "model.py", "m_true_loso")
    lab_m = load_mod(ROOT / "my_sub8" / "labeling.py", "l_true_loso")
    hook = AcquisitionHook(lab_m.acquisition_function)
    m.SUBJ_THETA.clear()
    m.DISABLE_RESP_LOOKUP = True
    m.DISABLE_FUZZY_LOOKUP = True

    all_rows = []
    for d_idx, pairs in enumerate(draws):
        rng = np.random.default_rng(1000 + d_idx)
        st = []
        for b, sid in pairs:
            g = data_all[b]["rows"][sid]
            uniq = g.item_id.unique().copy()
            rng.shuffle(uniq)
            n_acq = (len(uniq) + 1) // 2
            acq, ev = list(uniq[:n_acq]), list(uniq[n_acq:])
            row_s = data_all[b]["subjects"].loc[sid]
            subj = {k: ("" if pd.isna(row_s.get(k)) else str(row_s.get(k)).strip()) for k in SUBJ_KEYS}
            items = data_all[b]["items"]
            b_alias = alias(b)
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
                "ev_y": evrows.y.values.astype(float), "ctx_sid": "subject_" + str(sid)[:6], "ctx_b": b_alias,
            })

        labeled = []
        for cap in CAPS:
            for p in st:
                ex_map, cn_map, tm, ts = pair_params[(p["b"], p["sid"])]
                m.ITEM_EXACT.clear()
                m.ITEM_EXACT.update(ex_map)
                m.ITEM_CANON.clear()
                m.ITEM_CANON.update(cn_map)
                m.BENCH_M[:] = [tm]
                m.BENCH_S[:] = [ts]
                m._item_cache.clear()
                while p["got"] < cap and p["pos"] < len(p["acq"]):
                    it = p["acq"][p["pos"]]
                    x = p["inp"][it]
                    ctx = {
                        "subject_id": p["ctx_sid"], "benchmark_id": p["ctx_b"],
                        "labels_remaining": 31 - p["got"], "labels_acquired": p["got"],
                        "max_labels": 31, "items_remaining": len(p["acq"]) - p["pos"],
                    }
                    pred = float(m.predict(x, labeled))
                    if hook.function(x, pred, labeled, ctx):
                        labeled.append([x, p["lab"][it]])
                        p["got"] += 1
                    p["pos"] += 1
            frozen = list(labeled)
            for p in st:
                ex_map, cn_map, tm, ts = pair_params[(p["b"], p["sid"])]
                m.ITEM_EXACT.clear()
                m.ITEM_EXACT.update(ex_map)
                m.ITEM_CANON.clear()
                m.ITEM_CANON.update(cn_map)
                m.BENCH_M[:] = [tm]
                m.BENCH_S[:] = [ts]
                m._item_cache.clear()
                pr = {it: float(m.predict(p["inp"][it], frozen)) for it in p["ev"]}
                preds = np.array([pr[it] for it in p["ev_items"]])
                br, unc, rel, res, wbin = murphy_exact(preds, p["ev_y"])
                all_rows.append({
                    "draw": d_idx, "pair_id": f"{d_idx}_{p['b']}_{p['sid']}",
                    "b": p["b"], "sid": str(p["sid"]), "cap": cap,
                    "brier": br, "rel": rel, "res": res, "unc": unc, "within_bin": wbin,
                })
    return summarize_rows(all_rows)


def main():
    t0 = time.perf_counter()
    print("=== 1. Weight Archive Audit ===", flush=True)
    w_audit = audit_weights()
    for k, v in w_audit.items():
        print(f"  {k}: bytes={v['file_bytes']}, suites={v['n_suites']}, items={v['n_items_total']} (n>=2:{v['n_items_ge2']}, n==1:{v['n_items_eq1']}), |d|>4.5:{v['item_d_gt_4p5']}, subj_keys={v['subj_keys_total']} (fp:{v['subj_full_fp']}, aliases:{v['subj_total_aliases']}), W_dom_max={v['W_dom_max_abs']}", flush=True)

    print("\n=== 2. Loading Local Suites & Building 8 Draws ===", flush=True)
    data_all = {b: load_bench(b) for b in LOCAL_SIX}
    draws = make_draws(data_all, n_draws=8, seed=2026)
    print(f"  Draws: {len(draws)}, Episodes: {sum(len(d) for d in draws)}, Unique pairs: {len({p for d in draws for p in d})}", flush=True)

    out = {"weights_audit": w_audit, "baselines": {}, "orig_v7": {}, "v8_clustered": {}, "acq_ablation": {}, "unseen_isolation": {}, "true_refit": {}}

    print("\n=== 3. Standard Baselines ===", flush=True)
    rm_mod = load_mod(ROOT / "baselines" / "running_mean" / "model.py", "baseline_rm")
    out["baselines"]["empirical_mean"] = eval_predictor_on_draws(empirical_mean_predict, None, data_all, draws)
    out["baselines"]["laplace_beta11"] = eval_predictor_on_draws(laplace_empirical_predict, None, data_all, draws)
    out["baselines"]["official_beta_binomial"] = eval_predictor_on_draws(rm_mod.predict, None, data_all, draws)
    for k, v in out["baselines"].items():
        print(f"  {k:24s}: ALC={v['alc_brier']:.4f} +/- {v['cluster_se']:.4f} (cluster CI {v['cluster_ci95'][0]:.4f}..{v['cluster_ci95'][1]:.4f}) | B0={v['briers_by_cap']['0']:.4f} B1={v['briers_by_cap']['1']:.4f} B3={v['briers_by_cap']['3']:.4f} B31={v['briers_by_cap']['31']:.4f}", flush=True)

    print("\n=== 4. Original 6-Suite v7 (Live 0.1610 Submission) ===", flush=True)
    for scen in ["LOSO", "PERTURBED", "UNSEEN_ITEMS", "LOBO", "IN_POOL"]:
        m7 = load_mod(PEER_DIR / "orig_sub7" / "model.py", f"orig_v7_{scen}")
        h7 = AcquisitionHook(load_mod(PEER_DIR / "orig_sub7" / "labeling.py", f"orig_l7_{scen}").acquisition_function)
        if scen in ("LOSO", "PERTURBED", "UNSEEN_ITEMS", "LOBO"):
            m7.SUBJ_THETA.clear()
        if scen in ("UNSEEN_ITEMS", "LOBO"):
            m7.DISABLE_EXACT_LOOKUP = True
            m7.DISABLE_FUZZY_LOOKUP = True
        if scen == "LOBO":
            m7.STRICT_LOBO = True
        res = eval_predictor_on_draws(m7.predict, h7, data_all, draws, scenario=("PERTURBED" if scen == "PERTURBED" else "NORMAL"))
        out["orig_v7"][scen] = res
        print(f"  orig_v7 {scen:12s}: ALC={res['alc_brier']:.4f} (cl_SE={res['cluster_se']:.4f}) | B0={res['briers_by_cap']['0']:.4f} B31={res['briers_by_cap']['31']:.4f}", flush=True)

    print("\n=== 5. v8 Clustered Bootstrap, Exact Murphy & Acquisition Policy Ablation ===", flush=True)
    for scen in ["LOSO", "PERTURBED", "UNSEEN_ITEMS", "LOBO", "IN_POOL"]:
        for acq_mode in ["active", "random"]:
            m8 = load_mod(ROOT / "my_sub8" / "model.py", f"v8_{scen}_{acq_mode}")
            h8 = AcquisitionHook(load_mod(ROOT / "my_sub8" / "labeling.py", f"l8_{scen}_{acq_mode}").acquisition_function) if acq_mode == "active" else None
            if scen in ("LOSO", "PERTURBED", "UNSEEN_ITEMS", "LOBO"):
                m8.SUBJ_THETA.clear()
                m8.DISABLE_RESP_LOOKUP = True
            if scen in ("UNSEEN_ITEMS", "LOBO"):
                m8.DISABLE_EXACT_LOOKUP = True
                m8.DISABLE_FUZZY_LOOKUP = True
            if scen == "LOBO":
                m8.STRICT_LOBO = True
            res = eval_predictor_on_draws(m8.predict, h8, data_all, draws, scenario=("PERTURBED" if scen == "PERTURBED" else "NORMAL"))
            if acq_mode == "active":
                out["v8_clustered"][scen] = res
            out["acq_ablation"][f"{scen}_{acq_mode}"] = res
        ra = out["acq_ablation"][f"{scen}_active"]
        rr = out["acq_ablation"][f"{scen}_random"]
        diff_alc = paired_cluster_diff(ra["ep_alcs"], rr["ep_alcs"], ra["ep_u_pairs"])
        diff_b1 = paired_cluster_diff(ra["by_cap_ep"]["1"], rr["by_cap_ep"]["1"], ra["ep_u_pairs"])
        diff_b3 = paired_cluster_diff(ra["by_cap_ep"]["3"], rr["by_cap_ep"]["3"], ra["ep_u_pairs"])
        out["acq_ablation"][f"{scen}_diff_active_minus_random"] = {"alc": diff_alc, "B1": diff_b1, "B3": diff_b3}
        print(
            f"  {scen:12s} | active={ra['alc_brier']:.4f} vs random={rr['alc_brier']:.4f} "
            f"(dALC={diff_alc['mean_diff']:+.4f}, dB1={diff_b1['mean_diff']:+.4f}, dB3={diff_b3['mean_diff']:+.4f})",
            flush=True,
        )

    print("\n=== 6. Clean UNSEEN_ITEMS LLTM Isolation (Regime B LLTM without Keyword Routing) ===", flush=True)
    # Test pure Regime B with LLTM (using 0.38*raw_d clipped to [-0.95, 0.95] WITHOUT setting is_rec=True)
    m8_iso = load_mod(ROOT / "my_sub8" / "model.py", "v8_iso_lltm")
    h8_iso = AcquisitionHook(load_mod(ROOT / "my_sub8" / "labeling.py", "l8_iso_lltm").acquisition_function)
    m8_iso.SUBJ_THETA.clear()
    m8_iso.DISABLE_RESP_LOOKUP = True
    m8_iso.DISABLE_EXACT_LOOKUP = True
    m8_iso.DISABLE_FUZZY_LOOKUP = True
    orig_resolve = m8_iso._resolve_item

    iso_cache = {}
    def resolve_pure_regimeB_lltm(item: dict):
        content = str(item.get("item_content") or "")
        feats = str(item.get("item_features") or "").strip()
        key = (content, feats)
        hit = iso_cache.get(key)
        if hit is not None:
            return hit
        ck = m8_iso._canon_h64(content)
        x_vec = m8_iso._extract_item_vec(content, feats)
        raw_d = float(np.dot(x_vec, m8_iso.W_LLTM_D))
        d_lltm = float(np.clip(0.38 * raw_d, -0.95, 0.95))
        res = (ck, d_lltm, 1.0, -1, 0.06, False)
        iso_cache[key] = res
        return res

    m8_iso._resolve_item = resolve_pure_regimeB_lltm
    out["unseen_isolation"]["v8_pure_regimeB_lltm"] = eval_predictor_on_draws(m8_iso.predict, h8_iso, data_all, draws)
    # Also v8 with DISABLE_LLTM=True (pure Regime B Beta-binomial + metadata)
    m8_noll = load_mod(ROOT / "my_sub8" / "model.py", "v8_noll")
    h8_noll = AcquisitionHook(load_mod(ROOT / "my_sub8" / "labeling.py", "l8_noll").acquisition_function)
    m8_noll.SUBJ_THETA.clear()
    m8_noll.DISABLE_RESP_LOOKUP = True
    m8_noll.DISABLE_EXACT_LOOKUP = True
    m8_noll.DISABLE_FUZZY_LOOKUP = True
    m8_noll.DISABLE_LLTM = True
    out["unseen_isolation"]["v8_no_lltm"] = eval_predictor_on_draws(m8_noll.predict, h8_noll, data_all, draws)
    # Compare with keyword-routed UNSEEN_ITEMS (already in v8_clustered["UNSEEN_ITEMS"])
    out["unseen_isolation"]["diff_pure_lltm_vs_no_lltm"] = paired_cluster_diff(
        out["unseen_isolation"]["v8_pure_regimeB_lltm"]["ep_alcs"],
        out["unseen_isolation"]["v8_no_lltm"]["ep_alcs"],
        out["unseen_isolation"]["v8_no_lltm"]["ep_u_pairs"],
    )
    out["unseen_isolation"]["diff_kw_routed_vs_pure_lltm"] = paired_cluster_diff(
        out["v8_clustered"]["UNSEEN_ITEMS"]["ep_alcs"],
        out["unseen_isolation"]["v8_pure_regimeB_lltm"]["ep_alcs"],
        out["unseen_isolation"]["v8_no_lltm"]["ep_u_pairs"],
    )
    print(
        f"  v8_no_lltm={out['unseen_isolation']['v8_no_lltm']['alc_brier']:.4f} | "
        f"v8_pure_regimeB_lltm={out['unseen_isolation']['v8_pure_regimeB_lltm']['alc_brier']:.4f} "
        f"(d={out['unseen_isolation']['diff_pure_lltm_vs_no_lltm']['mean_diff']:+.4f}) | "
        f"v8_kw_routed_UNSEEN={out['v8_clustered']['UNSEEN_ITEMS']['alc_brier']:.4f} "
        f"(d_vs_pure={out['unseen_isolation']['diff_kw_routed_vs_pure_lltm']['mean_diff']:+.4f})",
        flush=True,
    )

    print("\n=== 7. True Refitted LOBO (5-Suite Refit per Held-Out Benchmark) ===", flush=True)
    lobo_res = run_true_refit_lobo(data_all, draws)
    out["true_refit"].update(lobo_res)
    for k, v in lobo_res.items():
        print(f"  {k:28s}: ALC={v['alc_brier']:.4f} (cl_SE={v['cluster_se']:.4f}, CI {v['cluster_ci95'][0]:.4f}..{v['cluster_ci95'][1]:.4f}) | B0={v['briers_by_cap']['0']:.4f} B31={v['briers_by_cap']['31']:.4f}", flush=True)
        print(f"    by_bench: { {b: round(d['alc_brier'], 4) for b, d in v['by_bench'].items()} }", flush=True)

    print("\n=== 8. True Refitted LOSO (Excluding Held-Out Subject from 2PL) ===", flush=True)
    loso_res = run_true_refit_loso(data_all, draws)
    out["true_refit"]["refit_loso"] = loso_res
    print(f"  refit_loso                  : ALC={loso_res['alc_brier']:.4f} (cl_SE={loso_res['cluster_se']:.4f}, CI {loso_res['cluster_ci95'][0]:.4f}..{loso_res['cluster_ci95'][1]:.4f}) | B0={loso_res['briers_by_cap']['0']:.4f} B31={loso_res['briers_by_cap']['31']:.4f}", flush=True)

    out_path = PEER_DIR / "peerreview_verified_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
