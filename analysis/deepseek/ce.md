# CE-aware forward-model matching in the p514-kz fusion cell

`analysis/deepseek/ce.md` · 2026-12-03 · read-only on `kaggle/`, `ext/`, `work/`, `data/`; no Kaggle calls.

## Verdict: NO-GO

The premise is false: **the fusion cell does not pass a fixed CE and does not ignore the query CE.** Cell 29 of
`kaggle/p514-kz/casmi26-p514-kz.ipynb` builds the runner input with `fuse.build_ice_input(test_df, ...)`, which copies
each query spectrum's own `collision_energy_ev` / `collision_energy_orig` / `collision_energy_orig_units` into the item
(`ext/ahmedberatozer__casmi26-iceberg/fuse.py` lines 48-51). Both runners — `ice_runner.py` and `gl_runner.py` (a fork
with byte-identical CE code) — then match **every covered query spectrum against a prediction at its own CE**:
CE = mean(`collision_energy_ev`) (or the mean of the numbers in `collision_energy_orig` when units are NCE), bucketed
`round(ce/5)*5`, min 5 eV; NaN-CE spectra fall back to the merged sum of predictions at 20/40/60 eV
(`spectrum_ce` / `ce_bucket` / `molecule_plan` / `score_molecule`). "Each query at its own CE" is already the shipped
behavior, so there is nothing to switch on, and the one alternative the task proposes (CE-merged prediction vs
CE-merged query) is already measured and **loses** on leak-free molecules (below). No patch.

## 1. What the cell actually passes (code audit)

- Cell 29 reads `test.parquet` raw and calls `build_ice_input(_test_df, _cands_by_mid, covered_only=True)` for ICE
  ([M+H]+/[M+Na]+ positive only); GLACIER gets the same items under the H1N1 policy (real [M+H]+ only, else
  [M+NH4]+/[M-H2O+H]+ relabelled as [M+H]+ proxies) — the proxy dict is `dict(sp)`, so the CE fields ride along.
- Scoring per molecule (both runners): for each covered spectrum, prediction at that spectrum's own CE bucket,
  entropy sim vs the cleaned query, then mean over the molecule's spectra (`ice_ex_mean` / `gl_ex_mean`).
- So the only place CE is "flattened" is a stepped spectrum: `ce_ev=[20,40,60]` → mean 40 → prediction at CE 40 vs the
  merged query. That is the exact alternative-vs-current question measured in §3.

## 2. What the query CEs actually are (`data/test.parquet`, 1,213 spectra, all timsTOF, all eV)

| pattern | spectra | share | current behavior |
|---|---:|---:|---|
| single CE 20 | 190 | 15.7% | prediction at 20 (own CE) |
| single CE 40 | 362 | 29.8% | prediction at 40 (own CE) |
| single CE 60 | 363 | 29.9% | prediction at 60 (own CE) |
| stepped [20,40,60] | 298 | 24.6% | prediction at mean = 40 vs merged query |

75.4% of query spectra already get the exact own-CE prediction. There is no hidden CE diversity being flattened: the
whole test lives on three buckets plus one stepped triple. (train.parquet for context: same 20/40/60-dominated mix,
13.3% NaN CE → the merged 20/40/60 path; NCE rows are train-side only, none in test.)

## 3. Measuring the alternative (CE-merged prediction vs CE-merged query) — already computed, re-judged leak-free

The isomer bench already ran both variants on CPU (`analysis/isobench/glacier_bench2.py --mode each`, 4.8 h stock +
19 h ft2): `glacier_stock`/`glacier_ft2` = per-spectrum prediction at `bucket(mean(ce_ev))` = **current p514-kz
behavior**; `glacier_each_*` = merged-CE query vs **merge of one prediction per listed CE**. I re-scored those cached
predictions (`work/isobench/scores_glacier{,_each}.json`, 1,461 molecules with ≥2 candidates) keeping only **leak-free**
molecules (truth InChIKey14 not in the MassSpecGym train fold, `ext/massspecgym/MassSpecGym.tsv`; n=609). No NIST data
involved. Validity control: on the 343 leak-free molecules whose plans are identical under both variants (single-CE
only) the paired ΔMRR is **exactly 0 (0 changed)** — the two runs differ only where the CE plan differs, so the
comparison is clean.

| population (leak-free) | n | current (stock ckpt) | each | paired ΔMRR (each−current) | 90% CI | W/L |
|---|---:|---:|---:|---:|---|---|
| multi-CE molecules (plan really differs) | 32 | 0.416 | 0.337 | **−0.079** | [−0.140, −0.024] | 4/9 |
| multi-CE molecules (ft2 ckpt) | 32 | 0.406 | 0.361 | −0.045 | [−0.100, +0.006] | 2/9 |
| all molecules | 609 | 0.406 (ens) | 0.403 (ens) | −0.0024 (p(d>0)=0.064) | [−0.006, +0.000] | 2/6 |
| all molecules (stock-only ckpt) | 609 | 0.382 | 0.378 | −0.0042 (p(d>0)=0.006) | [−0.008, −0.001] | 4/9 |
| fused pop + 0.5 z(gl) | 609 | 0.493 | 0.494 | tie | | |
| enveda-timsTOF part | 36 | 0.351 | 0.326 | −0.024 (ns, tiny n) | [−0.074, +0.011] | 2/4 |
| exact test pattern (20,40,60) | 5 | — | — | no power (1 changed mol) | | |

Reading: switching stepped-spectra handling from "prediction at mean CE 40" to "merge the 20/40/60 predictions"
**hurts** where it changes anything (−0.079 MRR on those molecules, stock ckpt, 4 wins / 9 losses, CI excluding 0) and
is a small negative overall. Mechanically plausible: the merged prediction re-normalises the sum of three
max-normalised single-CE predictions, which distorts the intensities the model actually calibrated, while the query's
peak set is dominated by the mid-CE spectrum. Prior art agrees: HANDOFF line 182 (isobench, 2026-10) — "GLACIER
per-CE … all add ~0 on the Enveda part → not submitted".

Also considered and skipped: max-over-CE (best single-CE prediction vs the merged query) — needs a new per-CE
prediction pass (~1 h CPU per checkpoint for the 32 multi-CE leak-free molecules), shares the same single-CE-vs-
merged-query mismatch, and sits inside a fusion channel that the 12-03 board just showed is saturated: ICE/GL weights
0.5/0.85 → 0.509, 0.5/1.0 → 0.509, 0.65/0.5 → 0.510 vs **0.514 at 0.5/0.5**. A CE-internal variant that measures
negative leak-free has no headroom to matter.

## 4. Conclusion

- The cell already implements the task's preferred behavior (per-spectrum own-CE matching, incl. the merged-prediction
  fallback for NaN CE); the only untested combination is measured and loses.
- **NO-GO: no patch for `kaggle/p514-kz/casmi26-p514-kz.ipynb`.** The 0.514 notebook stays as is.

## Files

| file | what it is |
|---|---|
| `analysis/deepseek/ce_dump_nb.py` → `work/ce_dump/` | p514-kz notebook cell dump (cell 29 = the fusion cell) |
| `analysis/deepseek/ce_data_check.py` → `work/ce_data_check.txt` | CE distributions: test/train parquet + isobench bench |
| `analysis/deepseek/ce_isobench_eval.py` → `work/ce_isobench_eval.txt` | leak-free re-eval, raw ckpt pairs |
| `analysis/deepseek/ce_isobench_eval2.py` → `work/ce_isobench_eval2.txt` | ensembles, per-library, (20,40,60) subset |
| `analysis/deepseek/ce_noise_control.py` | identical-plan control (ΔMRR exactly 0) vs multi-CE signal |
| `analysis/deepseek/ce_sanity.py`, `ce_env_check.py` | per-candidate delta audit; enveda-part CE/instrument audit |
