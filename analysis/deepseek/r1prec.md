# Precision of two more rank-1 writers

## Verdict

**Keep `MASS_LEAD_OFF=5.0`, `MASS_LIB_TAU=0.90`, `APRIOR_LAM=0.5`, and `APRIOR_PROTECT_LIB=0.90`. No old/new replacement is justified.** The current settings have the best or joint-best behavior in these small validation panels. Loosening mass to 3 ppm adds one wrong fair-class-2 promotion; increasing APRIOR's lambda to 0.75 or 1.0 adds only wrong fair-class-2 promotions. `APRIOR_KEEP1=False` itself remains unproven: it has three correct non-fair promotions but **zero fires in the 15 fair class-2 lists**, so there is no clean estimate of its precision there.

## 1. Why these two writers

**Unlocked APRIOR** was chosen because it can change many leaders, has no leak-free head-precision measurement, and is currently being tested on the leaderboard. Its trainer and reranker are fully reproducible from `data/train.parquet`, candidate SMILES, and observed adducts. The upstream APRIOR-G fingerprint experiment is a different gate and does not answer this question.

**Mass rank-1** was chosen because it is deterministic and needs no fitted model, yet has no leak-free replacement-precision measurement. Its visible audit reports zero moves, so it is less active than APRIOR but still important to test: a rare correct promotion can matter.

I did **not** substitute NPX or E180X. The pinned mixed natural-product knowledge table is absent locally. The older LOTUS metadata gives 146,202 first-block keys, not that table, so using it would change the gates. E180X also fires on the synthetic `enveda-180` validation stratum rather than on the clean NP stratum, making a pooled number misleading.

## 2. Panel and leakage controls

- Sanpier supplies 273,833 structures, of which **27,383 are validation identities**. This is a random identity split, not a scaffold-disjoint split. Only its best-validation checkpoint is guaranteed clean; validation does not make other fitted pipelines clean.
- There are 59 unique validation truth keys in the 18 simulation runs. I selected one list per truth, prioritizing **v69-fair > v66 > v65 > v62**, leaving **58 lists**: 41 non-fair, **15 fair class-2**, and two fair class-1. `OHEFFKYYKJVVOX` was excluded because no candidates remained after `sub_rank <= 25`.
- These are **proxy pre-gate lists**, not actual a511 snapshots. The runs did not execute mass, APRIOR, NPX, or E180X, so appending the two writers is valid without reversing an earlier gate. They do not establish the exact a511 ordering or marginal effect after later writers. Candidate order is actual `sub_rank`, with 99 excluded, not the intermediate `final_rank`.
- Query spectra reproduce `kaggle/nb_src/v69/c04.py`: the full `SIM_SET` literal, supported adducts, `num_peaks >= 3`, source-specific rows, `random_state=0`, distinct adducts first, and at most six spectra. Raw `sim_truth.ik` joins to `train.inchikey14`; `sim_truth.key` is used only for validation membership.
- **Verification:** all ten validation molecules in v62 shard 0 have exactly the same selected spectrum row IDs as `work/msgpt/sim0_test.parquet` (10/10 match, zero mismatches). This catches errors that a neutral-mass-only comparison would miss.
- APRIOR training removed **all 27,383 validation keys before** the seed-0 sample of 60,000 `enveda-180` structures. It used four LightGBM models with 300 trees each, as in the notebook. Label rates were 0.9325, 0.3651, 0.0574, and 0.0490. There is no ExtLib snapshot in these panels, hence `protected_apex=0`; only the `library_max` shield can be reconstructed.

Thus the numbers below measure **conditional gate behavior on truth-labelled proxy lists**, not end-to-end leak-free a511 performance. Fair class-1 retains other reference spectra and is reported separately from fair class-2. Thresholds were explored and reported on the same small panel; there is no independent tuning split, so small changes are not evidence for an LB edit.

## 3. Mass rank-1 replay

### Exact gate

The replay uses cell 20 lines 449–461:

```python
if (len(_l) >= 2 and V8_LIB.get(_mid, 0.0) < _m_lib_tau and _l[0] in ppm
        and abs(ppm[_l[0]] - _m_center) > _m_lead_off):
    for _s in _l[1:3]:
        if _s in ppm and abs(ppm[_s] - _m_center) <= _m_free:
            _l = [_s] + [x for x in _l if x != _s]
            break
```

Cell 20 lines 374–403 computes `nm = precursor_mz - ADDUCT_SHIFT`, keeps `nm > 50`, takes its median per molecule, then computes `ppm = (exact_mw - nm) / nm * 1e6`. `MASS_CENTER=-1.5` and `MASS_FREE=3.0`; only old ranks 2–3 can replace the leader.

### Threshold results

`fires / n` and **new-rank-1 correct / fires** are shown. “Non-fair” is the 41-list cohort; fair class-2 is the 15-list cohort. Fair class-1 (two lists) had no fires anywhere in this table.

| sweep | non-fair fires | non-fair correct | fair class-2 fires | fair class-2 correct |
|---|---:|---:|---:|---:|
| `MASS_LEAD_OFF=3` | 2/41 | **2/2 (1.00)** | 1/15 | **0/1 (0.00)** |
| `MASS_LEAD_OFF=4` | 2/41 | **2/2 (1.00)** | 0/15 | — |
| **`MASS_LEAD_OFF=5` (current)** | 2/41 | **2/2 (1.00)** | 0/15 | — |
| `MASS_LEAD_OFF=6` | 2/41 | **2/2 (1.00)** | 0/15 | — |
| `MASS_LEAD_OFF=8` | 0/41 | — | 0/15 | — |
| `MASS_LEAD_OFF=10` | 0/41 | — | 0/15 | — |

At fixed `MASS_LEAD_OFF=5`, every `MASS_LIB_TAU` in `{0.80, 0.85, 0.90, 0.95, 1.01}` gives the same two non-fair promotions, both correct, and zero fair class-2 promotions. The two firing truths are `JWRGWOZLPWIZAV` and `KMFCOWGXEVKVHO`; they are not repeated-version counts.

**Decision:** keep 5 ppm and 0.90. The 3 ppm arm introduces `OGWKCGZFUXNPDA` as a wrong fair-class-2 replacement. There are too few independent fires to support any other change.

## 4. Unlocked APRIOR replay

### Exact gate

The replay uses cell 33's `ap_rerank` with `keep1=False`:

```python
score = [-gamma * math.log(i + 1) + lam * (v if v is not None else med)
         for i, v in enumerate(ll)]
order = sorted(range(len(candidates)), key=lambda i: (-score[i], i))
```

`gamma=1.5`; unscored candidates receive the upper median known log-likelihood. `APRIOR_PROTECT=True` pins lists with `library_max >= APRIOR_PROTECT_LIB`. No ExtLib-promoted leader exists in these panels, so no additional ExtLib shield applies.

### Lambda sweep (`APRIOR_PROTECT_LIB=0.90`)

| `APRIOR_LAM` | non-fair fires | non-fair correct | fair class-2 fires | fair class-2 correct |
|---:|---:|---:|---:|---:|
| 0.25 | 2/41 | **2/2 (1.00)** | 0/15 | — |
| 0.35 | 2/41 | **2/2 (1.00)** | 0/15 | — |
| **0.50 (current)** | 3/41 | **3/3 (1.00)** | 0/15 | — |
| 0.65 | 4/41 | 3/4 (0.75) | 0/15 | — |
| 0.75 | 4/41 | 3/4 (0.75) | 2/15 | **0/2 (0.00)** |
| 1.00 | 5/41 | 4/5 (0.80) | 3/15 | **0/3 (0.00)** |

The three current-setting correct promotions are `JWRGWOZLPWIZAV`, `PVSIWGFKCZWYGE`, and `QGVDMDVNZQSASM`. The same non-fair break, `SGNGWWDRNPIPTL`, occurs at 0.65, 0.75, and 1.00.

### Library-shield sweep (`APRIOR_LAM=0.5`)

| `APRIOR_PROTECT_LIB` | non-fair fires | non-fair correct | fair class-2 fires | fair class-2 correct |
|---:|---:|---:|---:|---:|
| 0.80 | 2/41 | **2/2 (1.00)** | 0/15 | — |
| 0.85 | 3/41 | **3/3 (1.00)** | 0/15 | — |
| **0.90 (current)** | 3/41 | **3/3 (1.00)** | 0/15 | — |
| 0.95 | 3/41 | **3/3 (1.00)** | 0/15 | — |
| 1.01 | 3/41 | **3/3 (1.00)** | 0/15 | — |

**Decision:** keep lambda 0.5 and shield 0.90. Stronger adduct weight only creates wrong fair-class-2 swaps. Lowering the shield threshold protects more leaders but does not improve the clean subset. `APRIOR_KEEP1=False` cannot be endorsed from the fair subset because it never fires there; its three non-fair successes are merely supporting evidence for the ongoing LB test, not a precision estimate for the hidden set.

## 5. Reproduce and inspect

Main code:

- `r1prec_common.py`: full `SIM_SET` query selection, `sub_rank` filtering, deduplication, cohort summaries.
- `r1prec_mass.py`: exact mass gate and adduct table.
- `r1prec_aprior.py`: exact trainer, features, log-likelihood, reranker, and validation exclusion.
- `r1prec_verify_query.py`: persisted spectrum-ID verification (10/10 pass).
- `r1prec_panel_check.py`: 58 lists and the one excluded truth key.

Outputs:

- `r1prec_mass_thresholds.csv`, `r1prec_mass_fires.csv`, `r1prec_mass_summary.json`
- `r1prec_aprior_thresholds.csv`, `r1prec_aprior_fires.csv`, `r1prec_aprior_summary.json`

Run with `py -3.14 -X utf8` from the repository root. All generated artifacts are under `analysis/deepseek/`; no notebook, leaderboard, web, or submission action was used.
