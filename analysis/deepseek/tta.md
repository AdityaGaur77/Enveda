# Test-time augmentation of the first-stage spectrum scorer — NO-GO

**Verdict: NO-GO.** Averaging 4–8 augmented views of the query spectrum does not lift first-stage
recall@25 or MRR@25 on a leak-free bench, at any ensemble size or averaging rule I tried.

Best honest numbers (8 views, mean of raw scores, full ±10 ppm window, n = 2342 molecules):

| | recall@25 | MRR@25 | top-1 |
|---|---|---|---|
| 1 view (base) | 0.9172 | 0.5323 | 0.3894 |
| 8 views | 0.9184 (**+0.0013**) | 0.5315 (**−0.0008**) | 0.3903 |

Recall moves by **+0.13 pt** against a GO bar of **+1 pt**, and MRR moves *down* with a CI that
contains the whole plausible gain (`[−0.0033, +0.0016]`). Even the required recall effect is ~7× larger
than anything measurable here, and the MRR requirement (+0.01, CI excluding 0) is nowhere close.
The augmentation idea is real in principle — 10 of the 194 "truth outside the top 25" molecules were
recovered — but it costs as many molecules as it saves (8 broken out of the 491 that sat at ranks 6–25),
and net recall is flat.

No patch to `kaggle/p514-kz/casmi26-p514-kz.ipynb` is included, because the verdict is NO-GO.

---

## 1. What is and is not closed

`HANDOFF.md:2414` lists "Closed: TTA, cespread, VT fill placement, 3rd VT scorer". That closure is
**test-time adaptation**, not augmentation: `analysis/deepseek/tta_feasibility.md` is pseudo-label
fine-tuning of `v80` on the test query set, measured at Δ ≈ 0.000 and closed on that basis. The
mechanism asked for here — *average the first-stage scorer over several views of the same query
spectrum*, no weight updates — is a different mechanism. It was opened on 12-02 (`HANDOFF.md:2528`)
and has not been measured before. So this file is the measurement of the open variant, not a re-run
of a closed one.

## 2. Instrument

Everything below is computed on a freshly rebuilt bench, not on stored scores:

* **Molecules**: the `np` stratum of `analysis/hardbench` (n = 2342). These are the sanpier
  *validation* molecules, i.e. molecules the scorer under test never trained on.
* **Candidates**: for each molecule, every pool structure inside its ±10 ppm window
  (`pool_meta.parquet`, mass-sorted, indexed by `win_lo/win_hi`), no cap and no popularity pre-cut.
  Total 149,109 unique pool ids, 209,131 (molecule, candidate) rows. Window median 47, mean 89, max 715.
* **First stage**: sanpier `best_validation_model.pt` (spectrum tower + fingerprint tower), scored as
  `score/temperature + fp_score_weight * (fp dot) / fp_bits`, averaged over the molecule's spectra,
  then ordered by `z(neural over the window) + 0.15 * popularity` — the same expression as
  `analysis/hardbench/build_bench.py::stage_neural`.
* **Views** (8): `base`, `drop20a`, `drop20b` (20 % peak dropout, two seeds), `linear` (linear instead
  of sqrt intensity), `top25` (25 most intense peaks), `noprec` (precursor peak removed), `jit15a`,
  `jit15b` (±1.5 ppm m/z jitter, two seeds). `peaks_view(..., 'base')` is asserted bit-identical to
  `ext/sanpier__…/features.peaks` on all 39,292 spectra (`tta_check_views.py`).
* **Averaging rules**: `mean` (mean of raw scores over views) and `zmean` (mean of per-view
  within-window z-scores), plus `rankmean` (mean of per-view ranks) as a control.

### Leak control

| check | result |
|---|---|
| truth structure in sanpier **train** fold | **0 / 2342** |
| truth structure in sanpier validation fold | 2342 / 2342 |
| NIST rows anywhere in the bench | **0** |
| GLACIER / ICEBERG used | **no** (so the MassSpecGym-fold rule does not bind) |
| competition NP panel spectra (`enveda-np-examples`) | excluded from scoring |
| stored `truth_win_rank` reproduced by the rebuild | **2339 / 2342 exact** (99.87 %) |

Libraries behind the query spectra: riken 10,329 · pluskal_ms2 8,693 · gnps 5,987 · mona 5,819 ·
massbank 4,225 · spectraverse 2,595 · msdial 1,431 · drug_plus 99 · enveda-180 11 · masaryk 9.
The 3 reproduction misses are near-ties off by ≤2 ranks (float32 storage vs the bench's float64
accumulation), against a median truth rank of 2 — they cannot move any aggregate here.

Baseline sanity: the rebuilt 1-view order reproduces `work/hardbench/baseline_report.json`'s stored
`eng` MRR to all four decimals (0.5323), independently of the rank list. Recall@25 = 0.9172, so 194
molecules have any headroom at all. Every TTA question here is a question about 194 molecules.

## 3. Results

Deltas are paired per-molecule bootstrap (10,000 resamples) against the 1-view order **of the same
rule family**; `+/−` counts molecules whose truth rank improved / worsened.

### Full ±10 ppm window (the only surface where recall@25 can actually change)

| order | rule | views | recall@25 | MRR@25 | top-1 | ΔMRR [95 % CI] | Δrecall | +/− |
|---|---|---|---|---|---|---|---|---|
| full | mean | 1 | 0.9172 | 0.5323 | 0.3894 | — | — | — |
| full | mean | 2 | 0.9146 | 0.5313 | 0.3915 | −0.0010 [−0.0040, +0.0020] | −0.0026 | 247/281 |
| full | mean | 4 | 0.9180 | 0.5305 | 0.3881 | −0.0018 [−0.0048, +0.0012] | +0.0009 | 275/252 |
| full | mean | 6 | 0.9184 | 0.5302 | 0.3881 | −0.0021 [−0.0048, +0.0006] | +0.0013 | 222/224 |
| full | mean | 8 | 0.9184 | 0.5315 | 0.3903 | −0.0008 [−0.0033, +0.0016] | +0.0013 | 204/210 |
| full | zmean | 6 | 0.9193 | 0.5306 | 0.3890 | −0.0016 [−0.0044, +0.0010] | +0.0021 | 223/218 |
| full | zmean | 8 | 0.9184 | 0.5316 | 0.3903 | −0.0007 [−0.0032, +0.0017] | +0.0013 | 207/212 |
| full | mean | aug 6 (no base view) | 0.9184 | 0.5305 | 0.3894 | −0.0018 [−0.0047, +0.0010] | +0.0013 | 234/241 |
| full | mean | aug 7 (no base view) | 0.9189 | 0.5313 | 0.3903 | −0.0010 [−0.0035, +0.0015] | +0.0017 | 223/229 |
| full | mean | 2 × jitter only | 0.9172 | 0.5323 | 0.3894 | +0.0000 [+0.0000, +0.0000] | 0.0000 | 1/0 |
| nn only (no popularity) | mean | 1 | 0.8540 | 0.4095 | 0.2733 | — | — | — |
| nn only | mean | 6 | 0.8561 | 0.4099 | 0.2728 | +0.0004 [−0.0021, +0.0029] | +0.0021 | 331/293 |
| nn only | mean | 8 | 0.8553 | 0.4092 | 0.2720 | −0.0003 [−0.0025, +0.0018] | +0.0013 | 293/288 |

`rankmean` is the only rule with an individually positive MRR delta (6 views: +0.0035 [+0.0004,
+0.0066]) — but its 1-view base is already 0.4957, i.e. 0.037 below the plain `mean` order, so it is
recovering its own damage, not beating the baseline. It is not a candidate.

### Where the 194 headroom molecules go

| ensemble | of 194 outside top-25: recovered | of 491 at ranks 6–25: broken | net molecules |
|---|---|---|---|
| 4 views | 10 (5.2 %) | 8 | +2 |
| 6 views | 8 (4.1 %) | 5 | +3 |
| 8 views | 7 (3.6 %) | 4 | +3 |
| aug 6 | 10 (5.2 %) | 7 | +3 |

Net +2 to +3 molecules out of 2342 = **+0.09 to +0.13 pt** recall. The mechanism fires, at roughly
1/80 of the rate it would need to.

### Deployable surface (re-ranking the frozen 25-row list)

The shipped notebook never rescores outside its frozen candidate list, so this is the only surface a
patch could touch: `ranking.rrf_order` over the 25 rows, neural term on the TTA score. The frozen list
here is the 1-view top-25, which makes this check **optimistic** (the real list comes from the public
engines and is independent of the model, so agreement with the neural ranker is overstated). Even so:

| ensemble | baseline MRR@25 (frozen list) | with RRF | Δ | +/− |
|---|---|---|---|---|
| 4 views | 0.5804 | 0.5777 | −0.0027 [−0.0039, −0.0015] | 78/283 |
| 6 views | 0.5804 | 0.5779 | −0.0024 [−0.0037, −0.0011] | 74/279 |
| 8 views | 0.5804 | 0.5780 | −0.0024 [−0.0036, −0.0010] | 72/280 |

Every ensemble loses on the surface that ships. There is no version of this idea that pays for itself
inside the frozen 25, and the window-level version that could theoretically recover the 194 loses MRR
too.

## 4. Why it is flat (diagnostics)

All figures from `work/tta/eval.json::view_diag`, n = 2214 molecules with >3 candidates.

* **The views are not different enough.** Spearman of each view's candidate ranking against `base`:
  `linear` 0.9955, `noprec` 0.9875, `drop20b` 0.9818, `drop20a` 0.9799, `top25` 0.9608.
  Averaging k correlated views reduces ranking noise by ~`sqrt((1+(k−1)ρ)/k)`; at ρ ≈ 0.98 and k = 8
  that is a 10 % noise cut on scores, not a new source of evidence.
* **±1.5 ppm jitter is a literal no-op** in this featurizer: Spearman vs base 0.99980 / 0.99988, and
  two jitter views change *nothing* (ΔMRR exactly 0.0000, 1 molecule moved). `features.peaks` bins
  m/z at 1/1000 Th, so 1.5 ppm at 500 Da is 0.00075 Th — sub-bin. The task's jitter view is
  deactivated by the quantization, and a jitter-only ensemble is a self-consistency check that the
  scorer is deterministic, nothing more.
* **Per-view truth rank is already near its floor**. Mean truth rank across views: base 10.76,
  linear 10.74, jit 10.76, top25 10.83, drop20a 10.87, noprec 10.90, drop20b 10.95. Every
  augmentation is a small *loss*; averaging a set of slightly-worse, highly-correlated rankers can at
  best land back on base, which is exactly what it does (−0.001 to −0.002).
* **Cross-view truth-rank SD is 1.26 ranks**, so the ensemble's whole possible gain is bounded by
  shrinking ~1.26 ranks of jitter on a quantity whose mean is 10.76 — not enough to cross 25 for more
  than a handful of molecules.

## 5. Why this is consistent with the board

New 12-03 facts: more ICE/GL weight hurts (0.5/0.85 → 0.509, 0.5/1.0 → 0.509, 0.65/0.5 → 0.510 vs
0.5/0.5 → 0.514), `vt2` 0.504, NLC 0.514, parent512 0.514, prior 1/(i+2) 0.513. Every reweighting of a
scorer that already ranks the frozen list is a ±0.005 move around 0.514 — the same magnitude and the
same sign pattern as the fused-25 results above (all negative). The board's binding constraint is that
the right structure is often not in the 25-row list at all, and TTA is a reordering device: it moves
the 194 out-of-list molecules by +0.09 pt. It cannot reach the constraint.

Historical transfer also argues against spending here: `rr8full` moved +0.012 offline and 0.455 on LB;
`ftA` beat stock offline and lost ~0.012 on LB; public-LB SE ≈ 0.016. A +0.001 mechanism would be
unmeasurable even if it were positive.

## 6. What would change the verdict

A GO needs ΔMRR@25 ≥ +0.01 with the CI excluding 0 **and** Δrecall@25 ≥ +1 pt. To get there the views
would have to be substantially less correlated than 0.96–0.99 — e.g. genuinely different
fragmentations (different CE, different adduct handling, in-silico MS/MS of the candidate rather than
perturbations of the query), i.e. a *second scorer with different information*, not a TTA of this one.
That is the already-open "forward MS/MS / ICEBERG weighting" line, and the 12-03 board says extra
weight there hurts too. I would not spend another bucket on view ensembles.

## 7. Reproduce

```
python analysis/deepseek/tta_check_views.py     # base view == features.peaks (39,292 spectra, 0 mismatch)
python analysis/deepseek/tta_build.py --shard 0 --nshard 3 --threads 4 --assemble 0   # ~23 min total, 3 shards
python analysis/deepseek/tta_build.py --shard 1 --nshard 3 --threads 4 --assemble 0
python analysis/deepseek/tta_build.py --shard 2 --nshard 3 --threads 4 --assemble 0
python analysis/deepseek/tta_assemble.py        # work/tta/cands.parquet (209,131 rows, 2342 molecules)
python analysis/deepseek/tta_validate.py        # 2339/2342 exact truth-rank reproduction
python analysis/deepseek/tta_eval.py --boot 10000
python analysis/deepseek/tta_leak_audit.py      # 0 in train fold, 0 NIST
```

Artefacts: `analysis/deepseek/work/tta/{cands.parquet, fp.npz, build_meta.json, eval.json, eval.log}`,
module extracts in `analysis/deepseek/work/tta/modules/`.

Caveat stated plainly: the first stage measured here is hardbench's window-level proxy
(neural + 0.15·popularity over ±10 ppm), not the deployed p514 first stage, which is assembled from
public engines plus a PubChem prior. It is the only instrument available that is leak-free *and*
rank-complete over the whole window; and since the deployed stage's list is narrower and already
filtered by three engines, the true deployable effect can only be smaller than the numbers above.
