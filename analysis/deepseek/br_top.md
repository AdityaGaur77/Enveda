NO-GO

# BR_TOP — what could beat the shared public stack?

## Defaults rejected

1. **Add a bigger model or another database.** Generic across competitions; the project already has broad PubChem/COCONUT coverage and many public scorers, and this is not a cheap isolated p531r2b change.
2. **Tune fusion, popularity, plant priors, or candidate depth.** These are the obvious shared-stack knobs. Their board record is negative, and small MRR movements are confounded by rank-convexity jitter.
3. **Clone the current neural swap with looser thresholds.** That duplicates r2d/r2w/r2x rather than explaining a different advantage. Per-spectrum voting, CE/adduct concordance, cross-adduct retrieval, duplicate leaders, and N1C/NETSWAP neighbours were also excluded because they are already closed or assigned elsewhere.

For the remaining choice: a generic OH reranker could fit another project, but a **precursor-dehydration-gated** OH swap is specific to this test's ten declared adducts and to the three absent from its visible file.

## Most plausible mechanism

The defensible explanation for the 0.55–0.59 scores is **domain-adapted training**, not another late-list trick:

- The official data page calls Enveda-180 instrument-matched but synthetic/drug-like; the test is NP-like. Only the 250 `enveda-np-examples` structures share the test pipeline.
- SpectraAI (0.558 in the 12-09 snapshot) explicitly disclosed MassSpecGym pretraining followed by fine-tuning on `train.parquet` ([disclosure](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765430)). DragonDu (0.546) used nearly the same public stack plus small custom rerankers. The highest teams need not all share one trick.
- The public checkpoints show the domain gap themselves: V10 reports MRR 0.82698 overall but 0.62737 on the 206 held-out NP examples; CrossPhys reports 0.75752 versus 0.52925 on that subset.

That mechanism does not imply that a cheap post-hoc proxy will work. I tested one and it did not earn a probe.

## The one exact p531r2b change tested

Append `analysis/deepseek/br_top_cell.py` **after cell 41**, leaving the r2b swap intact:

```text
if the molecule has [M-H2O+H]+, [M-2H2O+H]+, or [M-H2O-H]- spectra
and RDKit [OX2H] count(rank 1) == 0
and RDKit [OX2H] count(rank 2) > 0:
    swap ranks 1 and 2; change nothing else
```

The file is disabled by default (`BR_TOP_H2O_ON = False`) after this NO-GO. Enabling it is the entire probe; there are no weights or new data attachments. It reads only `submission.csv` and `test.parquet`, is atomic and fail-closed, preserves every candidate multiset, writes `br_top_h2o_audit.json`, and leaves the visible commit's submission unchanged while writing a dry-run file. Local dry-run and rerun harnesses pass.

**Price:** 0.0000 MRR@25 on 218 relevant held-out queries; 14 fires, zero rescues, zero breaks. The held-out test half is also exactly 0.0000, below the jitter mean and no greater than its p95. **Risk:** the zero is uninformative about an upper bound because sanpier is weak on these full pools, and there is no Enveda-domain, jnliang-held-out dehydration set. Do not spend a submission slot.

## Why dehydration was the best cheap candidate

The official hidden set uses ten adducts. The three missing from the visible train-copy file are the dehydration forms above. The shipped adduct-pattern prior omits them; ICE/GL proxy only `[M-H2O+H]+`; the neural kits accept all three. In the closest library, 22/250 NP-example molecules have dehydration spectra. The earlier adduct-set model could fit only seven adducts because the three dehydration labels were too rare in its Enveda-180 training slice.

A hard necessary-donor filter was rejected before ranking:

| true adduct population | zero OH/NH/SH donor | fewer than two OH |
|---|---:|---:|
| single positive dehydration, external libraries | 6.2% | 53.9% |
| double positive dehydration, external libraries | 3.7% | 20.1% |
| negative dehydration, external libraries | 4.0% | 16.8% |

The narrower zero-OH contrast is real: zero OH occurs in **11.9%** of single-dehydration truths versus **53.5%** of ordinary `[M+H]+` truths in the same external libraries; the corresponding zero-OH rate is 7.0% for double and 4.7% for negative dehydration. Thus the rule uses a likelihood contrast, not the false claim that water loss requires a particular donor count.

## Leak-free protocol

- R5/R8 cannot price this rule directly: their scored lists have no dehydration queries. The 94 TOF dehydration molecules in the external R5 source all occur in `train.parquet`, so calling them external holdouts would be wrong.
- The replacement bench contains **218 non-example, sanpier-validation TOF molecules / 561 spectra**. Every molecule appearing in `enveda-np-examples`, under any adduct, is excluded. All spectra pass the same 25 ppm mass-consistency screen; maximum observed error is 23.765 ppm. Selection used metadata and splits only, before ranks were read.
- Full same-formula pools were capped at 2000 with truth retained: **218/218 truths present, 239,976 candidates, median pool 1,104**. Only sanpier `best_validation_model.pt` scored them (53.1 s total). No final/refit checkpoint was loaded.
- Zero of the 218 queries overlap the jnliang train-exclusion mask, so V9/V10/CP/V11 were deliberately **not** used; scoring them would leak.
- The rule was frozen before ranks. Evaluation is tie-averaged MRR@25 on an md5 split (113 fit / 105 test), with paired bootstrap CIs, **200** score-jitter draws over `(0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)` selected on fit, and **500** within-list OH-permutation draws.

## Result

| split | n | baseline MRR | arm MRR | fires | rescues | breaks | ΔMRR@25 [paired 95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 218 | 0.067394 | 0.067394 | 14 | 0 | 0 | **0.000000 [0, 0]** |
| fit | 113 | 0.067388 | 0.067388 | 5 | 0 | 0 | **0.000000 [0, 0]** |
| test | 105 | 0.067401 | 0.067401 | 9 | 0 | 0 | **0.000000 [0, 0]** |

Baseline truth coverage was 8 at rank 1, 11 in the top two, 20 in the top five, 50 in the top 25, and 157 in the top 300. None of the strict rule's fires touched a truth at rank 1 or 2. This is why the result is **NO-GO for lack of supporting effect**, not a claim that the true effect is identically zero.

| held-out test control | actual | control mean | control p95 | reading |
|---|---:|---:|---:|---|
| swap Δ, score jitter (200 fit-selected draws) | 0.000000 | +0.000024 | 0.000000 | fails to beat mean or p95 |
| arm MRR, score jitter | 0.067401 | 0.067173 | 0.074139 | fails |
| swap Δ, OH-label permutation (500 draws) | 0.000000 | −0.002667 | +0.004762 | p(control ≥ actual) = 0.512 |

Using the NP-example dehydration prevalence only for extrapolation gives **2.26 expected fires per 400** and **0.0000 expected MRR**. Examples were never used to fit or price the rule.

## Do not widen it

The bounded alternatives were evaluated without changing the primary verdict:

| geometry | fires | rescues | breaks | ΔMRR@25 |
|---|---:|---:|---:|---:|
| strict rank 2, zero-OH leader | 14 | 0 | 0 | 0.000000 |
| first OH candidate in ranks 2–5 | 24 | 0 | 0 | 0.000000 |
| maximum-OH candidate in ranks 2–5 | 24 | 0 | 0 | 0.000000 |
| rank 2 has more OH than rank 1 | 44 | 0 | 0 | 0.000000 |
| maximum OH in ranks 2–5 exceeds leader | 97 | 1 | 4 | **−0.011162** |

The last arm loses 2.433 RR units (−0.020796 fit, −0.000794 test). Fit selects the original strict rule at zero, not a wider rescue. There is no second idea to ship.

## Artifacts and reproduction

- Final measurements: `work/br_top_h2o_results.json`, `work/br_top_h2o_variants.json`, `work/br_top_h2o_per_query.parquet`.
- Provenance: `work/br_top_h2o_selection.json`, `work/br_top_h2o_jn_overlap.json`; zero NP-example and zero jnliang-exclusion overlap are asserted.
- Probe: `analysis/deepseek/br_top_cell.py` (disabled); validator: `analysis/deepseek/br_top_cell_validate.py` (dry run unchanged; one intended rerun swap; multisets preserved).

```bash
py -3.14 -X utf8 analysis/deepseek/an_h2o.py
py -3.14 -X utf8 analysis/deepseek/br_top_h2o_split_probe.py
py -3.14 -X utf8 analysis/deepseek/br_top_h2o_build_queries.py
py -3.14 -X utf8 analysis/deepseek/br_top_h2o_validate.py
py -3.14 -X utf8 analysis/deepseek/r5_build_pools.py 0 8 --q br_top_h2o_queries.parquet --tag _br_top_h2o
py -3.14 -X utf8 analysis/deepseek/br_top_h2o_score.py --workers 4 --threads 2 --depth 2000
py -3.14 -X utf8 analysis/deepseek/br_top_h2o_evaluate.py --draws 200 --perm-draws 500
py -3.14 -X utf8 analysis/deepseek/br_top_h2o_variants.py
py -3.14 -X utf8 analysis/deepseek/br_top_cell_validate.py
```

No push, submit, post, or writes outside `analysis/deepseek/` were made.
