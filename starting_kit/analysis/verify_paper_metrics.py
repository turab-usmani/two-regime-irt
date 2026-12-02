"""Run complete verification audit of all stored results, Codabench logs, and live local evaluations."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "analysis"))

from streaming_ingestion import AcquisitionHook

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
    return {"rows": rows, "items": it, "subjects": sb, "eligible": elig}


def murphy_decomposition(preds: np.ndarray, y: np.ndarray, n_bins: int = 10) -> tuple[float, float, float, float]:
    y = np.asarray(y, dtype=float)
    preds = np.asarray(preds, dtype=float)
    N = len(y)
    if N == 0:
        return 0.0, 0.0, 0.0, 0.0
    y_bar = float(np.mean(y))
    uncertainty = y_bar * (1.0 - y_bar)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.clip(np.digitize(preds, bins) - 1, 0, n_bins - 1)
    reliability = 0.0
    resolution = 0.0
    for k in range(n_bins):
        mask = bin_indices == k
        n_k = int(np.sum(mask))
        if n_k > 0:
            p_k = float(np.mean(preds[mask]))
            y_k = float(np.mean(y[mask]))
            reliability += (n_k / N) * ((p_k - y_k) ** 2)
            resolution += (n_k / N) * ((y_k - y_bar) ** 2)
    brier = float(np.mean((preds - y) ** 2))
    return brier, uncertainty, reliability, resolution


def perturb_text(text: str, mode: int) -> str:
    if mode == 0:
        return text
    if mode == 1:
        return "  " + text.replace("\n", "\r\n").replace(" ", "  ") + "\n"
    if mode == 2:
        return "Solve the following benchmark task carefully:\n\n" + text + "\n\nProvide your final answer."
    return text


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


def run_eval_variant(
    version_name: str,
    sub_dir: Path,
    scenario: str,
    data: dict,
    draws: list[list[tuple[str, str]]],
    ablation_flags: dict | None = None,
):
    t_load0 = time.perf_counter()
    m = load_mod(sub_dir / "model.py", f"mod_{version_name}_{scenario}_{int(time.time()*1000)%100000}")
    load_time_s = time.perf_counter() - t_load0

    hook = None
    if (sub_dir / "labeling.py").exists():
        hook = AcquisitionHook(
            load_mod(sub_dir / "labeling.py", f"lab_{version_name}_{scenario}_{int(time.time()*1000)%100000}").acquisition_function
        )

    # Reset all flags first
    for flag in ("DISABLE_EXACT_LOOKUP", "DISABLE_FUZZY_LOOKUP", "DISABLE_LLTM", "DISABLE_RESP_LOOKUP", "STRICT_LOBO"):
        if hasattr(m, flag):
            setattr(m, flag, False)

    if scenario == "LOSO":
        if hasattr(m, "SUBJ_THETA"):
            m.SUBJ_THETA.clear()
        if hasattr(m, "SUBJECT_OFFSETS"):
            m.SUBJECT_OFFSETS.clear()
        if hasattr(m, "DISABLE_RESP_LOOKUP"):
            m.DISABLE_RESP_LOOKUP = True
    elif scenario == "PERTURBED":
        if hasattr(m, "SUBJ_THETA"):
            m.SUBJ_THETA.clear()
        if hasattr(m, "SUBJECT_OFFSETS"):
            m.SUBJECT_OFFSETS.clear()
        if hasattr(m, "DISABLE_RESP_LOOKUP"):
            m.DISABLE_RESP_LOOKUP = True
        if hasattr(m, "DISABLE_EXACT_LOOKUP"):
            # Perturb mode 2 wraps every prompt so exact/canonical hashes miss
            pass
    elif scenario == "UNSEEN_ITEMS":
        if hasattr(m, "SUBJ_THETA"):
            m.SUBJ_THETA.clear()
        if hasattr(m, "SUBJECT_OFFSETS"):
            m.SUBJECT_OFFSETS.clear()
        if hasattr(m, "DISABLE_RESP_LOOKUP"):
            m.DISABLE_RESP_LOOKUP = True
        if hasattr(m, "DISABLE_EXACT_LOOKUP"):
            m.DISABLE_EXACT_LOOKUP = True
            m.DISABLE_FUZZY_LOOKUP = True
            m.DISABLE_LLTM = False
        if hasattr(m, "ITEM"):
            m.ITEM.clear()
            if hasattr(m, "_hash_cache"):
                m._hash_cache.clear()
        if hasattr(m, "ITEM_OFFSETS"):
            m.ITEM_OFFSETS.clear()
    elif scenario == "LOBO":
        if hasattr(m, "SUBJ_THETA"):
            m.SUBJ_THETA.clear()
        if hasattr(m, "SUBJECT_OFFSETS"):
            m.SUBJECT_OFFSETS.clear()
        if hasattr(m, "DISABLE_RESP_LOOKUP"):
            m.DISABLE_RESP_LOOKUP = True
        if hasattr(m, "DISABLE_EXACT_LOOKUP"):
            m.DISABLE_EXACT_LOOKUP = True
            m.DISABLE_FUZZY_LOOKUP = True
            m.DISABLE_LLTM = False
            m.STRICT_LOBO = True
        if hasattr(m, "ITEM"):
            m.ITEM.clear()
            if hasattr(m, "_hash_cache"):
                m._hash_cache.clear()
        if hasattr(m, "ITEM_OFFSETS"):
            m.ITEM_OFFSETS.clear()

    if ablation_flags:
        for k, v in ablation_flags.items():
            if hasattr(m, k):
                setattr(m, k, v)

    all_rows = []
    call_times_ms = []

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

            # In PERTURBED, wrap prompt (mode 2) so Tier 1 misses and Tier 2 MinHash is tested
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
                "b": b,
                "sid": sid,
                "acq": acq,
                "pos": 0,
                "got": 0,
                "ev": ev,
                "inp": inp_cache,
                "lab": lab,
                "ev_items": evrows.item_id.values,
                "ev_y": evrows.y.values.astype(float),
                "ctx_sid": "subject_" + str(sid)[:6],
                "ctx_b": b_alias,
            })

        labeled = []
        for cap in CAPS:
            for p in st:
                while p["got"] < cap and p["pos"] < len(p["acq"]):
                    it = p["acq"][p["pos"]]
                    x = p["inp"][it]
                    ctx = {
                        "subject_id": p["ctx_sid"],
                        "benchmark_id": p["ctx_b"],
                        "labels_remaining": 31 - p["got"],
                        "labels_acquired": p["got"],
                        "max_labels": 31,
                        "items_remaining": len(p["acq"]) - p["pos"],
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
                t0 = time.perf_counter()
                pr = {it: float(m.predict(p["inp"][it], frozen)) for it in p["ev"]}
                dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(p["ev"]), 1)
                call_times_ms.append(dt_ms)
                preds = np.array([pr[it] for it in p["ev_items"]])
                br, unc, rel, res = murphy_decomposition(preds, p["ev_y"])
                all_rows.append({
                    "scenario": scenario,
                    "version": version_name,
                    "draw": d_idx,
                    "pair_id": f"{d_idx}_{p['b']}_{p['sid']}",
                    "b": p["b"],
                    "sid": str(p["sid"]),
                    "n_eval": len(p["ev_y"]),
                    "cap": cap,
                    "brier": br,
                    "rel": rel,
                    "res": res,
                    "unc": unc,
                })

    df = pd.DataFrame(all_rows)
    w_map = dict(zip(CAPS, W))
    df["w"] = df["cap"].map(w_map)
    df["wb"] = df["w"] * df["brier"]
    df["w_rel"] = df["w"] * df["rel"]
    df["w_res"] = df["w"] * df["res"]
    df["w_unc"] = df["w"] * df["unc"]

    pair_df = df.groupby("pair_id", sort=False)[["wb", "w_rel", "w_res", "w_unc"]].sum()
    pair_alcs = pair_df["wb"].values

    # Bootstrap SE & 95% CI across the evaluated pairs
    n_p = len(pair_alcs)
    bs_rng = np.random.default_rng(20261107)
    idx_mat = bs_rng.integers(0, n_p, size=(10000, n_p))
    bs_means = pair_alcs[idx_mat].mean(axis=1)
    se_alc = float(np.std(bs_means, ddof=1))
    ci_lo, ci_hi = float(np.percentile(bs_means, 2.5)), float(np.percentile(bs_means, 97.5))

    briers_by_cap = {str(c): float(df[df["cap"] == c]["brier"].mean()) for c in CAPS}
    murphy_by_cap = {}
    for c in CAPS:
        sub_c = df[df["cap"] == c]
        murphy_by_cap[str(c)] = {
            "rel": float(sub_c["rel"].mean()),
            "res": float(sub_c["res"].mean()),
            "unc": float(sub_c["unc"].mean()),
            "brier": float(sub_c["brier"].mean()),
        }

    murphy_alc = {
        "rel": float(pair_df["w_rel"].mean()),
        "res": float(pair_df["w_res"].mean()),
        "unc": float(pair_df["w_unc"].mean()),
        "brier": float(pair_df["wb"].mean()),
    }

    return {
        "n_draws": len(draws),
        "n_pairs": int(n_p),
        "n_unique_pairs": int(df.groupby(["b", "sid"]).ngroups),
        "load_time_s": float(load_time_s),
        "mean_predict_ms_per_item": float(np.mean(call_times_ms)),
        "alc_brier": float(np.mean(pair_alcs)),
        "alc_se": se_alc,
        "alc_ci95": [ci_lo, ci_hi],
        "briers_by_cap": briers_by_cap,
        "murphy_by_cap": murphy_by_cap,
        "murphy_alc": murphy_alc,
        "pair_alcs": pair_alcs.tolist(),
    }


def paired_bootstrap_diff(alcs_a: list[float], alcs_b: list[float], n_boot: int = 10000, seed: int = 20261107):
    arr_a = np.asarray(alcs_a, dtype=np.float64)
    arr_b = np.asarray(alcs_b, dtype=np.float64)
    diff = arr_a - arr_b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(np.mean(diff)),
        "se_diff": float(np.std(bs, ddof=1)),
        "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
    }


def inspect_stored_pkls():
    results_dir = ROOT / "analysis" / "results"
    out = {}
    if results_dir.exists():
        w_map = dict(zip(CAPS, W))
        for p in sorted(results_dir.glob("*.pkl")):
            df = pd.read_pickle(p)
            if isinstance(df, pd.DataFrame) and "brier" in df.columns and "cap" in df.columns:
                df = df.copy()
                df["w"] = df["cap"].map(w_map)
                df["wb"] = df["w"] * df["brier"]
                pair_alcs = df.groupby(["draw", "b", "sid"])["wb"].sum()
                by_cap = df.groupby("cap")["brier"].mean().to_dict()
                out[p.name] = {
                    "n_draws": int(df["draw"].nunique()),
                    "n_pair_evals": int(len(pair_alcs)),
                    "alc_brier": float(pair_alcs.mean()),
                    "briers_by_cap": {str(k): float(v) for k, v in by_cap.items()},
                }
    return out


def main():
    print("1. Inspecting stored analysis/results/*.pkl ...")
    stored_pkls = inspect_stored_pkls()
    for k, v in stored_pkls.items():
        print(f"  {k}: ALC={v['alc_brier']:.4f}, B0={v['briers_by_cap'].get('0'):.4f}, B31={v['briers_by_cap'].get('31'):.4f}")

    print("\n2. Loading local benchmark data and generating 8 draws x 8 pairs = 64 pair evaluations ...")
    data = {b: load_bench(b) for b in EVAL_BENCHES}
    draws = make_draws(data, n_draws=8, seed=2026)
    unique_pairs = set(pair for d in draws for pair in d)
    print(f"Generated {len(draws)} draws ({sum(len(d) for d in draws)} pair evaluations, {len(unique_pairs)} unique (benchmark, subject) pairs)")

    scenarios_out = {}
    paired_diffs = {}

    # Note: my_sub7 was overwritten with v8 weights at the end of build_v8_all.py,
    # let's check if my_sub6 or any other version differs, and run v1, v5, v6, v7, v8 + ablations
    configs = [
        # LOSO
        ("LOSO", "v1", ROOT / "my_sub", None),
        ("LOSO", "v5", ROOT / "my_sub5", None),
        ("LOSO", "v6", ROOT / "my_sub6", None),
        ("LOSO", "v8", ROOT / "my_sub8", None),
        # PERTURBED
        ("PERTURBED", "v1", ROOT / "my_sub", None),
        ("PERTURBED", "v5", ROOT / "my_sub5", None),
        ("PERTURBED", "v8_no_lsh", ROOT / "my_sub8", {"DISABLE_FUZZY_LOOKUP": True}),
        ("PERTURBED", "v8", ROOT / "my_sub8", None),
        # UNSEEN_ITEMS (Tier 3 LLTM active, Tier 1 & 2 disabled)
        ("UNSEEN_ITEMS", "v1", ROOT / "my_sub", None),
        ("UNSEEN_ITEMS", "v5", ROOT / "my_sub5", None),
        ("UNSEEN_ITEMS", "v8_no_lltm", ROOT / "my_sub8", {"DISABLE_LLTM": True}),
        ("UNSEEN_ITEMS", "v8", ROOT / "my_sub8", None),
        # LOBO (Strict novel benchmark schema: Tier 1 & 2 disabled, STRICT_LOBO=True)
        ("LOBO", "v1", ROOT / "my_sub", None),
        ("LOBO", "v5", ROOT / "my_sub5", None),
        ("LOBO", "v6", ROOT / "my_sub6", None),
        ("LOBO", "v8", ROOT / "my_sub8", None),
        # IN_POOL (Transductive in-bank upper bound)
        ("IN_POOL", "v1", ROOT / "my_sub", None),
        ("IN_POOL", "v5", ROOT / "my_sub5", None),
        ("IN_POOL", "v8_no_resp", ROOT / "my_sub8", {"DISABLE_RESP_LOOKUP": True}),
        ("IN_POOL", "v8", ROOT / "my_sub8", None),
    ]

    for scen, var_name, sdir, flags in configs:
        print(f"Running {scen} / {var_name} ...", flush=True)
        res = run_eval_variant(var_name, sdir, scen, data, draws, ablation_flags=flags)
        scenarios_out.setdefault(scen, {})[var_name] = res
        print(
            f"  -> {scen:12s} | {var_name:10s}: ALC={res['alc_brier']:.4f} +/- {res['alc_se']:.4f} "
            f"[95% CI: {res['alc_ci95'][0]:.4f}, {res['alc_ci95'][1]:.4f}] "
            f"| B0={res['briers_by_cap']['0']:.4f} | B1={res['briers_by_cap']['1']:.4f} "
            f"| B3={res['briers_by_cap']['3']:.4f} | B7={res['briers_by_cap']['7']:.4f} "
            f"| B15={res['briers_by_cap']['15']:.4f} | B31={res['briers_by_cap']['31']:.4f}",
            flush=True,
        )

    for scen in scenarios_out:
        paired_diffs[scen] = {}
        v8_alcs = scenarios_out[scen]["v8"]["pair_alcs"]
        for other_var, other_data in scenarios_out[scen].items():
            if other_var == "v8":
                continue
            paired_diffs[scen][f"v8_vs_{other_var}"] = paired_bootstrap_diff(v8_alcs, other_data["pair_alcs"])

    # Parse Codabench verbatim logs and Chao1 bounds from codabench_runs_parsed.parquet
    cb_df = pd.read_parquet(ROOT / "analysis" / "codabench_runs_parsed.parquet")
    pairs_df = cb_df.groupby(["run_id", "version", "subject_id", "benchmark_id"]).first().reset_index()
    pair_counts = pairs_df.groupby(["subject_id", "benchmark_id"]).size().value_counts().sort_index()
    subj_counts = pairs_df.groupby("subject_id")["run_id"].nunique().value_counts().sort_index()
    f1 = int(pair_counts.get(1, 0))
    f2 = int(pair_counts.get(2, 0))
    s_obs = int(len(pairs_df.groupby(["subject_id", "benchmark_id"])))
    chao_pairs = float(s_obs + (f1 ** 2) / (2 * max(f2, 1)))
    s_f1 = int(subj_counts.get(1, 0))
    s_f2 = int(subj_counts.get(2, 0))
    s_obs_subj = int(pairs_df["subject_id"].nunique())
    s_chao = float(s_obs_subj + (s_f1 ** 2) / (2 * max(s_f2, 1)))
    chao1_summary = {
        "n_runs": int(pairs_df["run_id"].nunique()),
        "total_pair_obs": int(len(pairs_df)),
        "unique_pairs_obs": s_obs,
        "pair_f1": f1,
        "pair_f2": f2,
        "chao1_pairs_est": chao_pairs,
        "unique_subjects_obs": s_obs_subj,
        "subj_f1": s_f1,
        "subj_f2": s_f2,
        "chao1_subjects_est": s_chao,
        "unique_benchmarks_obs": int(pairs_df["benchmark_id"].nunique()),
        "n_eval_min": int(cb_df["n_eval"].min()),
        "n_eval_max": int(cb_df["n_eval"].max()),
        "n_eval_mean": float(pairs_df["n_eval"].mean()),
    }
    cb_summary = {}
    for run_id in cb_df["run_id"].unique():
        sub = cb_df[cb_df["run_id"] == run_id]
        piv_b = sub.pivot(index=["subject_id", "benchmark_id", "n_eval"], columns="budget", values="brier").reset_index()
        piv_e = sub.pivot(index=["subject_id", "benchmark_id", "n_eval"], columns="budget", values="ece").reset_index()
        rows = []
        for idx, r in piv_b.iterrows():
            b_vals = [float(r[c]) for c in CAPS]
            e_vals = [float(piv_e.loc[idx, c]) for c in CAPS]
            alc_b = float(np.sum(W_ARR * np.array(b_vals)))
            alc_e = float(np.sum(W_ARR * np.array(e_vals)))
            rows.append({
                "subject_id": r["subject_id"],
                "benchmark_id": r["benchmark_id"],
                "n_eval": int(r["n_eval"]),
                "alc_brier": alc_b,
                "alc_ece": alc_e,
                "B0": b_vals[0],
                "B1": b_vals[1],
                "B3": b_vals[2],
                "B7": b_vals[3],
                "B15": b_vals[4],
                "B31": b_vals[5],
            })
        cb_summary[str(run_id)] = {
            "n_pairs": len(rows),
            "mean_n_eval": float(np.mean([x["n_eval"] for x in rows])),
            "mean_alc_brier": float(np.mean([x["alc_brier"] for x in rows])),
            "mean_alc_ece": float(np.mean([x["alc_ece"] for x in rows])),
            "mean_B0": float(np.mean([x["B0"] for x in rows])),
            "mean_B1": float(np.mean([x["B1"] for x in rows])),
            "mean_B3": float(np.mean([x["B3"] for x in rows])),
            "mean_B7": float(np.mean([x["B7"] for x in rows])),
            "mean_B15": float(np.mean([x["B15"] for x in rows])),
            "mean_B31": float(np.mean([x["B31"] for x in rows])),
            "pairs": sorted(rows, key=lambda x: x["alc_brier"]),
        }

    out_data = {
        "stored_pkls": stored_pkls,
        "eval_protocol": {
            "caps": CAPS,
            "weights": W,
            "n_draws": len(draws),
            "n_pair_evaluations": sum(len(d) for d in draws),
            "n_unique_pairs": len(unique_pairs),
            "benchmarks": EVAL_BENCHES,
        },
        "scenarios": scenarios_out,
        "paired_diffs": paired_diffs,
        "chao1_bounds": chao1_summary,
        "codabench_verbatim_runs": cb_summary,
    }

    out_path = ROOT / "analysis" / "verified_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nSaved verified metrics to {out_path}")


if __name__ == "__main__":
    main()
