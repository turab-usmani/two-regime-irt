# Two-Regime Bayesian IRT for Adaptive Item-Level Response Prediction

Code, model weights and results for the NeurIPS 2026 competition report *Two-Regime Bayesian Item Response Theory for Adaptive Item-Level Response Prediction* (AIMS Predictive AI Evaluation Challenge, submission 65). The paper is in [`paper/neurips_2026.pdf`](paper/neurips_2026.pdf), and a summary of changes since the submitted version is in [`CHANGES.md`](CHANGES.md).

Everything runs on CPU with `numpy`/`pandas`. On an Intel Core i7-6600U laptop (2 cores, 8 GB RAM), the full set of experiments takes about 15 minutes.

## Contents

| Path | What it is |
|---|---|
| `orig_sub7/` | **Final Codabench submission** (`orig_v7`, 6 calibration suites, live Brier ALC 0.1610): `model.py`, `labeling.py`, `model_weights_v7.npz` |
| `orig_sub8/` | 83-suite variant (`v8`, live ≈ 0.18): same layout, `model_weights_v8.npz` |
| `starting_kit/my_sub*/` | Earlier versions used for comparison rows: `my_sub` = v1, `my_sub5` = v5, `my_sub6` = v6, `my_sub8` = v8. `my_sub7` is the package the reviewers received, which holds the **v8** weights under the name `model_weights_v7.npz` (same SHA-256 as `orig_sub8/model_weights_v8.npz`) |
| `starting_kit/analysis/build_v8_all.py` | Offline calibration of `v8` (2PL, LLTM, MinHash, feature table, `RESP_H64`) |
| `starting_kit/analysis/train_v7.py` | Offline calibration of `orig_v7` |
| `starting_kit/analysis/verify_paper_metrics.py` | Original local evaluation (v1/v5/v6/v8 switch regimes, Codabench log parsing) → `verified_metrics.json` |
| `starting_kit/analysis/codabench_runs_parsed.parquet` | Per-pair scores from our five logged Codabench runs |
| `starting_kit/tools/streaming_ingestion.py`, `starting_kit/baselines/running_mean/` | From the organizers' starting kit: the streaming acquisition harness and the official Beta-binomial baseline |
| `peerreview_experiments.py` | Draws, baselines, switch regimes, acquisition ablation, Murphy decomposition, `Refit-LOSO`, first `Refit-LOBO` → `peerreview_verified_results.json` |
| `run_orig_v7_refit_lobo.py` | `Refit-LOBO` for the final `orig_v7` submission (appends to `peerreview_verified_results.json`) |
| `peerreview_addendum.py` | `v8` `Refit-LOBO` with a fitted domain classifier, `orig_v7` refit with `train_v7.py`'s own penalties, strict `Refit-LOSO`, Tier 1 coverage → `peerreview_addendum_results.json` |
| `list_v8_suites.py`, `calibration_suites_v8.json` | Recovers the 83 suites calibrated into `v8` (paper Table 9) |
| `fetch_data.py` | Downloads the data, pinned to the snapshot we used |
| `paper/` | LaTeX source of the paper |

## Where each result in the paper comes from

| Paper | Script → output key |
|---|---|
| Table 1 (baselines, switch regimes, `orig_v7`, `v8`) | `peerreview_experiments.py` → `baselines`, `orig_v7`, `v8_clustered`, `unseen_isolation`; v1/v5 rows from `verify_paper_metrics.py` |
| Table 2, Table 7 (refits) | `Refit-LOSO`, `v8` strict: `peerreview_experiments.py` → `true_refit`; `v8` routed (0.2662): `peerreview_addendum.py` → `v8_refit_lobo_wdom_routing_on`; `orig_v7` (0.2100 / 0.2799): `run_orig_v7_refit_lobo.py` → `true_refit.orig_v7_*` |
| Table 3 (acquisition vs. random) | `peerreview_experiments.py` → `acq_ablation` |
| Tables 4 and 8 (Murphy decomposition) | `peerreview_experiments.py` → `v8_clustered.*.murphy_*` |
| Table 5 (artifact statistics) | `peerreview_experiments.py` → `weights_audit` |
| Table 6 (version progression, live runs) | `verify_paper_metrics.py`, `codabench_runs_parsed.parquet` |
| Table 9 (83 suites) | `list_v8_suites.py`, `calibration_suites_v8.json` |

The `v8` routed `Refit-LOBO` stored in `peerreview_verified_results.json` (0.2558) comes from an earlier run that left the domain classifier at zero; the paper reports the corrected 0.2662 from `peerreview_addendum.py`.

## Reproducing

```bash
pip install -r requirements.txt

# 1. Data: the six local suites, pinned to Measurement Data Bank snapshot 54074453
python fetch_data.py

# 2. Experiments (run in this order; the second appends to the first's output)
python peerreview_experiments.py
python run_orig_v7_refit_lobo.py
python peerreview_addendum.py

# 3. Optional: the original evaluation and the 83-suite list
python starting_kit/analysis/verify_paper_metrics.py
python fetch_data.py --with-bank      # about 1.2 GB
python list_v8_suites.py
```

Seeds are fixed in the code: draws use seed 2026, per-draw splits 1000 + d, and the bootstrap 20261107.

**Data note.** We ran the experiments on a copy of the six local suites downloaded in September 2026. That copy matches snapshot `54074453` exactly for five suites. For `multi_swebench`, the snapshot has one extra item and different `trial` labels; the response values are identical. Results reproduced from the snapshot may therefore differ slightly in the last digits for `multi_swebench` rows.

**Rebuilding the weights.** `build_v8_all.py` and `train_v7.py` rebuild the archives, but `build_v8_all.py` downloads from the data bank's latest `main`, which has changed since we built `v8`. Its output may not match `model_weights_v8.npz` exactly. The six large suites we removed by hand (`dtap_bench`, `erbench`, `realtimeqa`, `sgrades`, `tabarena`, `ultrafeedback`) are not excluded in the script itself. You do not need to rebuild anything to reproduce the paper's tables, since the shipped weights are included.

## Data and licenses

The code and model weights in this repository are released under the [MIT License](LICENSE). The exceptions are the two starting-kit files from the challenge organizers and the NeurIPS style file, which keep their owners' terms.

The data come from the [Measurement Data Bank](https://huggingface.co/datasets/aims-foundations/measurement-db) (Truong, Truong & Koyejo, 2026). Its curation layer is licensed CC BY-SA 4.0, and each benchmark keeps its upstream license. We do not redistribute the data; `fetch_data.py` downloads it. Licenses of the six local suites, per the data bank metadata: MathArena CC BY-NC-SA 4.0 / CC BY-SA 4.0, MMDocRAG CC BY-NC 4.0, Multi-SWE-bench Apache-2.0, SWE-rebench CC BY 4.0, REAL and ResearchCodeBench unspecified.
