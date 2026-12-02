"""Run True Refitted LOBO on orig_v7 (the 6-suite final Codabench submission) + record CPU/RAM specs."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

import peerreview_experiments as pe
import build_v8_all as b8

PEER_DIR = Path(__file__).resolve().parent
ROOT = PEER_DIR / "starting_kit"


def fit_orig_v7_weights_on_suites(data_all: dict, train_suites: list[str], out_npz: Path):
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
            ex_k = hashlib.sha256(content.strip().encode("utf-8")).hexdigest()[:16]
            cn_k = hashlib.sha256(b8.canon(content).encode("utf-8")).hexdigest()[:16]
            all_items_rows.append({
                "b_idx": b_idx,
                "content": content,
                "item_features": feats,
                "d": float(d_dict[iid]),
                "a": float(a_dict[iid]),
                "n_subj": int(n_dict[iid]),
                "ex_key": ex_k,
                "cn_key": cn_k,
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

    # Fit ridge domain classifier W_dom over training suites (as in train_v7.py)
    Y_dom = np.zeros((len(prim_df), len(bench_names)), dtype=np.float32)
    for r_i, bi in enumerate(prim_df["b_idx"].values):
        Y_dom[r_i, int(bi)] = 1.0
    W_dom = np.linalg.solve(Xw.T @ Xw + 50.0 * np.eye(X_all.shape[1], dtype=np.float32), Xw.T @ (Y_dom * np.sqrt(sw_norm)[:, None])).astype(np.float32)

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
        ex_keys=items_df["ex_key"].values.astype("U16"),
        cn_keys=items_df["cn_key"].values.astype("U16"),
        item_d=items_df["d"].values.astype(np.float16),
        item_a=items_df["a"].values.astype(np.float16),
        item_b=items_df["b_idx"].values.astype(np.int16),
        item_n=np.clip(items_df["n_subj"].values, 0, 32000).astype(np.int16),
        feat_keys=feat_agg["item_features"].values.astype("U120"),
        feat_d=feat_agg["d_mean"].values.astype(np.float16),
        feat_b=feat_agg["b_idx"].values.astype(np.int16),
        feat_n=np.clip(feat_agg["n_subj"].values, 0, 32000).astype(np.int16),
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


def main():
    t0 = time.perf_counter()
    data_all = {b: pe.load_bench(b) for b in pe.LOCAL_SIX}
    draws = pe.make_draws(data_all, n_draws=8, seed=2026)

    tmp_dir = PEER_DIR / "_tmp_refit_v7"
    tmp_dir.mkdir(exist_ok=True)
    refit_paths = {}
    for held_b in ["matharena", "multi_swebench", "real_webagents"]:
        train_suites = [s for s in pe.LOCAL_SIX if s != held_b]
        npz_p = tmp_dir / f"v7_lobo_excl_{held_b}.npz"
        print(f"Refitting orig_v7 LOBO excluding {held_b} ...", flush=True)
        fit_orig_v7_weights_on_suites(data_all, train_suites, npz_p)
        refit_paths[held_b] = npz_p

    out = {}
    for mode_name, strict_flag in [("orig_v7_refit_lobo_shipped_path", False), ("orig_v7_refit_lobo_strict_regimeB", True)]:
        mods, hooks = {}, {}
        for held_b, npz_p in refit_paths.items():
            m = pe.load_mod(PEER_DIR / "orig_sub7" / "model.py", f"mv7_{mode_name}_{held_b}")
            m._item_cache.clear()
            m.ITEM_EXACT.clear()
            m.ITEM_CANON.clear()
            m.FEAT_TABLE.clear()
            m._load_weights(npz_p)
            m.STRICT_LOBO = strict_flag
            mods[held_b] = m
            lab_m = pe.load_mod(PEER_DIR / "orig_sub7" / "labeling.py", f"lv7_{mode_name}_{held_b}")
            hooks[held_b] = pe.AcquisitionHook(lab_m.acquisition_function)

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
                subj = {k: ("" if pd.isna(row_s.get(k)) else str(row_s.get(k)).strip()) for k in pe.SUBJ_KEYS}
                items = data_all[b]["items"]
                b_alias = pe.alias(b)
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
            for cap in pe.CAPS:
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
                    br, unc, rel, res, wbin = pe.murphy_exact(preds, p["ev_y"])
                    all_rows.append({
                        "draw": d_idx, "pair_id": f"{d_idx}_{p['b']}_{p['sid']}",
                        "b": p["b"], "sid": str(p["sid"]), "cap": cap,
                        "brier": br, "rel": rel, "res": res, "unc": unc, "within_bin": wbin,
                    })
        out[mode_name] = pe.summarize_rows(all_rows)
        v = out[mode_name]
        print(f"  {mode_name}: ALC={v['alc_brier']:.4f} +/- {v['cluster_se']:.4f} CI=[{v['cluster_ci95'][0]:.4f},{v['cluster_ci95'][1]:.4f}] B0={v['briers_by_cap']['0']:.4f} B3={v['briers_by_cap']['3']:.4f} B31={v['briers_by_cap']['31']:.4f}", flush=True)
        print(f"    by_bench: { {b: round(d['alc_brier'], 4) for b, d in v['by_bench'].items()} }", flush=True)

    # Append to peerreview_verified_results.json
    res_path = PEER_DIR / "peerreview_verified_results.json"
    full = json.load(open(res_path))
    full["true_refit"].update(out)
    full["hardware"] = {"processor": platform.processor(), "machine": platform.machine(), "python": platform.python_version()}
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
