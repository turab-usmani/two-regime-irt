# Changes Since the Submitted Version

This file summarizes how the report changed between the version submitted for review and the final version in [`paper/neurips_2026.pdf`](paper/neurips_2026.pdf). The revisions follow the peer reviews, which found mismatches between the paper and the code, a version-attribution error, and experiments that did not test what they claimed to. The paper was also retitled *Two-Regime Bayesian Item Response Theory for Adaptive Item-Level Response Prediction*, dropping a cold-start claim the results do not support.

## Method description now matches the code

Section 2 was rewritten to describe the frozen `model.py` and `labeling.py` constant by constant:

- **Tier 2 (MinHash):** transfer weight $\hat{J}^{1.5} \cdot n/(n+3.5)$ and item variance $0.15(1-\hat{J})$.
- **Tier 3 has three branches**, not just an LLTM fallback:
  - 3a, an exact feature-table lookup;
  - 3b, a keyword heuristic that routes items with tags such as `competition=` or `lang=` into Regime A;
  - 3c, a hand-coded structural offset that sends items to Regime B.
  Clips (±1.35 / ±0.95 / ±0.15) and variances (0.18 / 0.06) are as in the code.
- **Regime A prior:** SDs 0.45 / 0.55 / 0.65 for exact, `#nr:` and `#name:` matches, with caps 1.05 / 1.35 and the cross-suite and metadata blending weights.
- **`RESP_H64`:** the stored response is blended in even when no revealed labels exist to check it (including at budget 0), at weight 0.35 for full fingerprints and 0.20 for aliases.
- **Regime B (Eq. 5):** corrected to the code's form, with the 0.85 centering of the subject's own item offsets and the final [0.015, 0.985] clip; the γ_B term and the p₀ clip were removed because the code has neither.
- **Hyperparameters:** a new paragraph lists every constant and states that all were chosen by hand on the 6 local suites rather than by cross-validation. Because those suites include the 3 evaluation suites, this is listed as a limitation.
- **orig_v7:** Appendix B confirms the final submission has the same keyword routing as v8 (plus a `tier=` tag).

## Corrected facts

- **Which model scored what.** The live 0.1610 came from `orig_v7` (6 calibration suites), which is the final submission. The submitted report attributed it to an 83-suite v7 and said v8 was never scored because the submission quota ran out. In fact v8 was scored once (≈ 0.18), and orig_v7 was kept because it scored better. No quota limit was reached.
- **Codabench runs.** All five logged runs are reported, and the two headline-only runs (R4, 0.22; R5, a v1 resubmission, 0.23) are named.
- **Weight archive.** Exact counts for v8: 71,988 items stored, of which 49,927 have at least two subjects; 118 items with |d| > 4.5; 1,917 subject keys including 866 aliases.
- **Calibration suites.** Six large suites (dtap_bench, erbench, realtimeqa, sgrades, tabarena, ultrafeedback) were removed by hand from v8, not three. The full list of 83 suites is now Table 9 (`list_v8_suites.py`, `calibration_suites_v8.json`).
- **Hidden-draw sizes.** Using observed Codabench evaluation sizes to tag `is_primary` suites (23 of 83) is disclosed as mild leakage of hidden-test information.
- **Brier decomposition (Eq. 2).** It now includes the within-bin residual term (Stephenson et al., 2008), so every row of Tables 4 and 8 reconciles up to rounding. The text now says the tables *illustrate* Proposition 1 rather than *confirm* it.

## New experiments

- **Baselines:** Empirical Mean (0.2541), Laplace Beta(1,1) (0.2175) and the official Beta-binomial (0.2107).
- **Pair-clustered confidence intervals** over the 34 unique pairs, since repeated draws of a pair are correlated. Evaluation covers 3 suites: mmdocrag has no subjects in the 80–240 item band.
- **Refit-LOSO:** each suite's 2PL is refit without the test subject. Result 0.1332 versus 0.2107 for the baseline; the bank-wide LOSO (0.1158) was 0.0174 too optimistic. The bank-wide metadata prior remains and is disclosed.
- **Refit-LOBO:** the calibration pipeline is refit on the 5 remaining local suites.
  - Routing off, both models match the baseline (v8 0.2105, orig_v7 0.2100).
  - The shipped keyword routing makes things worse: v8 0.2662, orig_v7 0.2799 (0.2704 with v7's own regularization).
  - An earlier run reported 0.2558 for v8; it had left the domain classifier at zero, and refitting it makes the result worse.
- **LLTM isolation:** a test-only variant that keeps items in Regime B attributes 0.0075 of the unseen-item gain to the LLTM and a further, non-significant 0.0051 to keyword routing. The shipped code never uses the LLTM inside Regime B.
- **Acquisition vs. random:** with the predictor held fixed on identical draws, the acquisition rule is indistinguishable from random selection in all five settings, including at 1 and 3 labels (|Δ| ≤ 0.0006).

## Writing, citations and reproducibility

- **Related work** paragraph added, citing Pacchiardi et al. (2024), Truong et al. (2025) and Zhou et al. (2026). A miscitation of Burnell et al. (2023) was fixed.
- **Data citations:** the Measurement Data Bank and all six local suites are now cited, with their licenses in checklist item 12. Several bibliography entries were corrected.
- **Reproducibility:** seeds are stated (draws 2026, splits 1000 + d, bootstrap 20261107), and the hardware is named (Intel Core i7-6600U, 8 GB RAM). All code, weights and results are in this repository.
- **Checklist:** follows the official NeurIPS 2026 template with all guidelines kept.
