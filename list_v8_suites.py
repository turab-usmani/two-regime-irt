import sys, os, glob, json
from pathlib import Path
import numpy as np, pandas as pd
PEER = Path(__file__).resolve().parent
sys.path.insert(0, str(PEER/"starting_kit"/"analysis"))
import build_v8_all as b8
cache_dir = os.path.expanduser("~/.cache/huggingface/hub/datasets--aims-foundations--measurement-db")
snap = Path(glob.glob(os.path.join(cache_dir, "snapshots", "*"))[0])
tc = json.load(open(snap/"tabular_checkpoint.json", encoding="utf-8"))
cand = list(b8.LOCAL_SIX) + list(b8.EXTRA_ROOT_BENCHES)
for b in tc["benchmarks"]:
    name=b["benchmark"]; tr=b["table_rows"]; ni=tr.get("items",0); ns=tr.get("subjects",0); nr=tr.get("responses",0); avg=nr/max(ns,1)
    if ns>=2 and nr<=120000 and ((65<=ni<=650) or (50<=avg<=400 and ni<=4000)):
        if name not in cand: cand.append(name)
out=[]; skipped=[]
for b in cand:
    L = b8.load_benchmark_tables(b, snap)
    if L is None: skipped.append((b,"not cached/loadable")); continue
    rp,it,sb = L
    if not {"subject_id","item_id","response"} <= set(rp.columns): skipped.append((b,"cols")); continue
    r = rp.dropna(subset=["subject_id","item_id","response"]).copy()
    r["response"]=pd.to_numeric(r["response"],errors="coerce"); r=r.dropna(subset=["response"]); r=r[(r.response>=0)&(r.response<=1)]
    if len(r)<50: skipped.append((b,"<50 responses")); continue
    c=r.groupby("subject_id")["item_id"].nunique()
    if (int(c.max()) if len(c) else 0)<60 and b not in b8.LOCAL_SIX: skipped.append((b,"<60 items/subject")); continue
    ev={int(x//2) for x in c.values if x>=80}; m=sorted(ev & b8.CODABENCH_EVAL_SIZES)
    th,d,a,n,tm,ts,agg=b8.fit_suite_2pl(r)
    if not d: skipped.append((b,"empty 2PL fit")); continue
    out.append({"suite":b,"items":int(len(it)),"subjects":int(r.subject_id.nunique()),"responses":int(len(r)),"t_mean":float(tm),"primary":bool(b in b8.LOCAL_SIX or m),"matched":m})
w=np.load(PEER/"orig_sub8"/"model_weights_v8.npz")
bm=w["bench_m"]
print("n_cand",len(cand),"n_kept",len(out),"weights",len(bm))
ok = len(out)==len(bm) and np.allclose([o["t_mean"] for o in out], bm, atol=1e-3)
print("t_mean match:", ok)
json.dump({"kept":out,"skipped":skipped}, open(PEER/"calibration_candidates_v8.json","w"), indent=1)
for s in ("tabarena","ultrafeedback","realtimeqa","naturebench","summeval"):
    print(s, [o for o in out if o["suite"]==s] or [x for x in skipped if x[0]==s])
