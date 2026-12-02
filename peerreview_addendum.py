"""Addendum experiments for the second peer-review revision.

Reuses the draws, splits, scoring and bootstrap of peerreview_experiments.py (same seeds), and adds:

A. v8 Refit-LOBO with a *fitted* domain classifier W_dom.
   peerreview_experiments.fit_v8_weights_on_suites saved W_dom = 0, so Branch 3b routed every
   tagged item to bank index 0. The shipped v8 archive has a fitted 2080x6 W_dom, so this run
   refits W_dom (ridge, lambda = 15, one-hot suite targets, as in train_v7.py) on the 5 training suites.
B. orig_v7 Refit-LOBO: the final Codabench submission's inference code (orig_sub7/model.py),
   with weights refit on the 5 remaining local suites in orig_v7's own format and feature
   extractors (v7 regularisation: lambda_subj = 15, LLTM lambda = 25 / intercept 0.1,
   a-head lambda = 60, W_dom lambda = 15; no v5 anchoring, which would leak the held-out suite).
   Run with keyword routing ON (as shipped) and with STRICT_LOBO = True.
C. Strict Refit-LOSO for v8: as Refit-LOSO, but FEAT_TABLE (built bank-wide, so it contains the
   held-out subject) is cleared and STRICT_LOBO = True so Tier-1 misses fall to Branch 3c.
   Also reports Tier-1 coverage of evaluation items under the refit tables.

Output: peerreview_addendum_results.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import peerreview_experiments as pe

PEER_DIR = pe.PEER_DIR
ROOT = pe.ROOT
TMP = PEER_DIR / "_tmp_refit"
TMP.mkdir(exist_ok=True)


# ---------------------------------------------------------------- shared evaluation loop
def eval_per_bench_models(mods: dict, hooks: dict, data_all, draws):
    """Same protocol as pe.run_true_refit_lobo, but with caller-supplied per-benchmark models."""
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
            inp = {}
            for it in uniq:
                r_it = items.loc[it]
                inp[it] = [dict(subj), {
                    "item_content": str(r_it["content"]),
                    "item_features": "" if r_it["item_features"] is None or pd.isna(r_it["item_features"]) else str(r_it["item_features"]),
                    "interactors": "",
                    "benchmark_id": b_alias,
                }]
            lab = {it: int(x.sample(1, random_state=int(rng.integers(1 << 30))).iloc[0]) for it, x in g.groupby("item_id").y}
            evrows = g[g.item_id.isin(ev)]
            st.append({"b": b, "sid": sid, "acq": acq, "pos": 0, "got": 0, "ev": ev, "inp": inp, "lab": lab,
                       "ev_items": evrows.item_id.values, "ev_y": evrows.y.values.astype(float),
                       "ctx_sid": "subject_" + str(sid)[:6], "ctx_b": b_alias})
        labeled = []
        for cap in pe.CAPS:
            for p in st:
                m, hook = mods[p["b"]], hooks[p["b"]]
                while p["got"] < cap and p["pos"] < len(p["acq"]):
                    it = p["acq"][p["pos"]]
                    x = p["inp"][it]
                    ctx = {"subject_id": p["ctx_sid"], "benchmark_id": p["ctx_b"],
                           "labels_remaining": 31 - p["got"], "labels_acquired": p["got"],
                           "max_labels": 31, "items_remaining": len(p["acq"]) - p["pos"]}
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
                all_rows.append({"draw": d_idx, "pair_id": f"{d_idx}_{p['b']}_{p['sid']}", "b": p["b"],
                                 "sid": str(p["sid"]), "cap": cap, "brier": br, "rel": rel, "res": res,
                                 "unc": unc, "within_bin": wbin})
    return pe.summarize_rows(all_rows)


def _fit_wdom(X: np.ndarray, b_idx: np.ndarray, n_suites: int, lam: float = 15.0) -> np.ndarray:
    Y = np.eye(n_suites, dtype=np.float32)[b_idx]
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1], dtype=np.float32), X.T @ Y).astype(np.float32)


# ---------------------------------------------------------------- A. v8 refit with fitted W_dom
def refit_v8_with_wdom(data_all, train_suites, out_npz: Path):
    pe.fit_v8_weights_on_suites(data_all, train_suites, out_npz)
    z = dict(np.load(out_npz, allow_pickle=False))
    X, bi = [], []
    for b_idx, b_name in enumerate(train_suites):
        it = data_all[b_name]["items"].reset_index()
        for _, row in it.iterrows():
            c = row.get("content")
            c = "" if c is None or pd.isna(c) else str(c)
            if not c.strip():
                continue
            f = row.get("item_features")
            f = "" if f is None or pd.isna(f) else str(f).strip()
            X.append(pe.b8.extract_item_vec(c, f))
            bi.append(b_idx)
    z["W_dom"] = _fit_wdom(np.vstack(X).astype(np.float32), np.array(bi), len(train_suites))
    np.savez_compressed(out_npz, **z)


# ---------------------------------------------------------------- B. orig_v7-format refit
def refit_v7_format(m7, data_all, train_suites, out_npz: Path):
    rows, subj_map, subj_meta, bench_m, bench_s = [], {}, [], [], []
    fp_keys = ("normalized_name", "provider", "release_date", "harness", "reasoning_effort", "harness_version")
    for b_idx, b in enumerate(train_suites):
        rp = data_all[b]["raw_r"][["subject_id", "item_id", "response"]].copy()
        theta, d_d, a_d, n_d, tm, ts, _ = pe.b8.fit_suite_2pl(rp)
        bench_m.append(tm)
        bench_s.append(ts)
        sb = data_all[b]["subjects"]
        for sid, th in theta.items():
            if sid not in sb.index:
                continue
            s_row = sb.loc[sid]
            if isinstance(s_row, pd.DataFrame):
                s_row = s_row.iloc[0]
            s = {k: ("" if pd.isna(s_row.get(k)) else str(s_row.get(k)).strip()) for k in sb.columns}
            fp = "|".join(str(s.get(k) or "").strip().lower() for k in fp_keys)
            subj_map.setdefault(f"{b_idx}#{fp}", []).append(th)
            nn = str(s.get("normalized_name") or "").strip().lower()
            if nn:
                subj_map.setdefault(f"{b_idx}#name:{nn}", []).append(th)
            subj_meta.append(((th - tm) / max(ts, 0.5), m7._extract_subject_vec(s)))
        it = data_all[b]["items"].reset_index()
        for _, row in it.iterrows():
            iid = row["item_id"]
            if iid not in d_d:
                continue
            c = row.get("content")
            c = "" if c is None or pd.isna(c) else str(c)
            if not c.strip():
                continue
            f = row.get("item_features")
            f = "" if f is None or pd.isna(f) else str(f).strip()
            rows.append({"b": b_idx, "c": c, "f": f, "d": float(d_d[iid]), "a": float(a_d[iid]), "n": int(n_d[iid])})
    df = pd.DataFrame(rows)
    Xs = np.vstack([v for _, v in subj_meta]).astype(np.float32)
    ys = np.array([t for t, _ in subj_meta], dtype=np.float32)
    A = Xs.T @ Xs + 15.0 * np.eye(Xs.shape[1], dtype=np.float32)
    A[0, 0] -= 15.0 * 0.99
    w_subj = np.linalg.solve(A, Xs.T @ ys).astype(np.float32)

    X = np.vstack([m7._extract_item_vec(c, f) for c, f in zip(df.c, df.f)]).astype(np.float32)
    n = df.n.values.astype(np.float32)
    rel = n >= 3
    sw = np.sqrt(np.clip(n, 1.0, 50.0))
    D = X.shape[1]
    reg = 25.0 * np.eye(D, dtype=np.float32)
    reg[0, 0] = 0.1
    Xw = X[rel] * sw[rel, None]
    w_d = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ (df.d.values[rel] * sw[rel])).astype(np.float32)
    w_a = np.linalg.solve(Xw.T @ Xw + 60.0 * np.eye(D, dtype=np.float32),
                          Xw.T @ ((df.a.values[rel] - 1.0) * sw[rel])).astype(np.float32)
    W_dom = _fit_wdom(X, df.b.values.astype(int), len(train_suites))

    feat = {}
    for _, r in df[(df.n >= 3) & (df.f != "")].iterrows():
        if r.f.lower() not in ("none", "nan", "null"):
            feat.setdefault(r.f, []).append((r.d, r.b))
    fk = sorted(feat)
    sigs, fd, fa, fb, fn = [], [], [], [], []
    for _, r in df[df.n >= 3].iterrows():
        sg = m7._minhash(m7._shingle_set(r.c))
        if sg is not None:
            sigs.append(sg); fd.append(r.d); fa.append(r.a); fb.append(r.b); fn.append(r.n)
    np.savez_compressed(
        out_npz,
        ex_keys=np.array([m7._exact_key(c) for c in df.c]),
        cn_keys=np.array([m7._canon_key(c) for c in df.c]),
        item_d=df.d.values.astype(np.float32), item_a=df.a.values.astype(np.float32),
        item_b=df.b.values.astype(np.int16), item_n=df.n.values.astype(np.int16),
        fuzzy_sigs=np.vstack(sigs).astype(np.uint32), fuzzy_d=np.array(fd, np.float32),
        fuzzy_a=np.array(fa, np.float32), fuzzy_b=np.array(fb, np.int16), fuzzy_n=np.array(fn, np.int16),
        feat_keys=np.array(fk), feat_d=np.array([np.mean([v[0] for v in feat[k]]) for k in fk], np.float32),
        feat_b=np.array([feat[k][0][1] for k in fk], np.int16), feat_n=np.array([len(feat[k]) for k in fk], np.int16),
        bench_m=np.array(bench_m, np.float32), bench_s=np.array(bench_s, np.float32),
        subj_keys=np.array(list(subj_map)), subj_theta=np.array([np.mean(v) for v in subj_map.values()], np.float32),
        w_subj=w_subj, w_lltm_d=w_d, w_lltm_a=w_a, W_dom=W_dom,
    )


def load_v7_with(npz: Path, name: str):
    m = pe.load_mod(PEER_DIR / "orig_sub7" / "model.py", name)
    for t in (m.ITEM_EXACT, m.ITEM_CANON, m.FEAT_TABLE, m.SUBJ_THETA, m._item_cache):
        t.clear()
    m._load_weights(npz)
    return m


# ---------------------------------------------------------------- C. strict Refit-LOSO
def run_strict_refit_loso(data_all, draws):
    """pe.run_true_refit_loso with FEAT_TABLE cleared and STRICT_LOBO=True (no bank-wide fallbacks)."""
    m_holder = {}
    orig_load = pe.load_mod

    def patched(path, name):
        m = orig_load(path, name)
        if name == "m_true_loso":
            m.FEAT_TABLE.clear()
            m.STRICT_LOBO = True
            m_holder["m"] = m
        return m

    pe.load_mod = patched
    try:
        res = pe.run_true_refit_loso(data_all, draws)
    finally:
        pe.load_mod = orig_load
    return res


def tier1_coverage(data_all, draws):
    """Share of evaluation items that hit Tier 1 (n_i >= 2) under the per-pair Refit-LOSO tables."""
    hit = tot = 0
    for d_idx, pairs in enumerate(draws):
        rng = np.random.default_rng(1000 + d_idx)
        for b, sid in pairs:
            g = data_all[b]["rows"][sid]
            uniq = g.item_id.unique().copy()
            rng.shuffle(uniq)
            ev = uniq[(len(uniq) + 1) // 2:]
            # keep rng in step with eval_predictor_on_draws (label sampling draws)
            for _, x in g.groupby("item_id").y:
                rng.integers(1 << 30)
            rp = data_all[b]["raw_r"]
            rp = rp[rp["subject_id"] != sid]
            n_other = rp.groupby("item_id")["subject_id"].nunique()
            for it in ev:
                tot += 1
                hit += int(n_other.get(it, 0) >= 2)
    return {"eval_items": tot, "tier1_hits": hit, "share": hit / max(tot, 1)}


def main():
    t0 = time.perf_counter()
    data_all = {b: pe.load_bench(b) for b in pe.LOCAL_SIX}
    draws = pe.make_draws(data_all, n_draws=8, seed=2026)
    out = {}
    evalb = [b for b in pe.EVAL_BENCHES if any(bb == b for d in draws for bb, _ in d)]
    print("eval benches:", evalb, flush=True)

    # A
    npz_v8 = {}
    for hb in evalb:
        tr = [s for s in pe.LOCAL_SIX if s != hb]
        p = TMP / f"lobo_wdom_excl_{hb}.npz"
        print("A: refit v8 + W_dom excluding", hb, flush=True)
        refit_v8_with_wdom(data_all, tr, p)
        npz_v8[hb] = p
    for mode, strict in (("routing_on", False), ("strict", True)):
        mods, hooks = {}, {}
        for hb in evalb:
            m = pe.load_mod(ROOT / "my_sub8" / "model.py", f"a_{mode}_{hb}")
            m._item_cache.clear()
            m._load_weights(npz_v8[hb])
            m.STRICT_LOBO = strict
            m.DISABLE_RESP_LOOKUP = True
            mods[hb] = m
            hooks[hb] = pe.AcquisitionHook(pe.load_mod(ROOT / "my_sub8" / "labeling.py", f"al_{mode}_{hb}").acquisition_function)
        out[f"v8_refit_lobo_wdom_{mode}"] = eval_per_bench_models(mods, hooks, data_all, draws)
        print(f"  v8 Refit-LOBO (fitted W_dom, {mode}): {out[f'v8_refit_lobo_wdom_{mode}']['alc_brier']:.4f}", flush=True)

    # B
    npz_v7 = {}
    for hb in evalb:
        tr = [s for s in pe.LOCAL_SIX if s != hb]
        p = TMP / f"lobo_v7fmt_excl_{hb}.npz"
        print("B: refit orig_v7 format excluding", hb, flush=True)
        m_tmp = pe.load_mod(PEER_DIR / "orig_sub7" / "model.py", f"v7_builder_{hb}")
        refit_v7_format(m_tmp, data_all, tr, p)
        npz_v7[hb] = p
    for mode, strict in (("routing_on", False), ("strict", True)):
        mods, hooks = {}, {}
        for hb in evalb:
            m = load_v7_with(npz_v7[hb], f"b_{mode}_{hb}")
            m.STRICT_LOBO = strict
            mods[hb] = m
            hooks[hb] = pe.AcquisitionHook(pe.load_mod(PEER_DIR / "orig_sub7" / "labeling.py", f"bl_{mode}_{hb}").acquisition_function)
        out[f"orig_v7_refit_lobo_{mode}"] = eval_per_bench_models(mods, hooks, data_all, draws)
        print(f"  orig_v7 Refit-LOBO ({mode}): {out[f'orig_v7_refit_lobo_{mode}']['alc_brier']:.4f}", flush=True)

    # paired differences vs official baseline
    rm = pe.load_mod(ROOT / "baselines" / "running_mean" / "model.py", "addendum_rm")
    base = pe.eval_predictor_on_draws(rm.predict, None, data_all, draws)
    out["official_beta_binomial"] = base
    out["paired_vs_baseline"] = {
        k: pe.paired_cluster_diff(out[k]["ep_alcs"], base["ep_alcs"], base["ep_u_pairs"])
        for k in list(out) if k.endswith(("routing_on", "strict"))
    }

    # C
    print("C: strict Refit-LOSO", flush=True)
    out["v8_refit_loso_strict"] = run_strict_refit_loso(data_all, draws)
    out["refit_loso_tier1_coverage"] = tier1_coverage(data_all, draws)
    print(f"  strict Refit-LOSO: {out['v8_refit_loso_strict']['alc_brier']:.4f}; coverage {out['refit_loso_tier1_coverage']}", flush=True)

    out["runtime_s"] = time.perf_counter() - t0
    with open(PEER_DIR / "peerreview_addendum_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Done in {out['runtime_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
