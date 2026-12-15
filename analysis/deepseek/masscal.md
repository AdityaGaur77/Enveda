# MASSCAL — global mass recalibration plus a Gaussian ppm likelihood

## Verdict: **NO-GO — do not patch `kaggle/p514-kz/casmi26-p514-kz.ipynb`**

Global recalibration works numerically: on held-out Enveda/timsTOF molecules, median absolute truth error falls from
**2.02 to 0.65 ppm**, and truth-versus-decoy discrimination improves. It does **not**, however, reliably shrink the
candidate window: at 10 ppm the median decoy count rises from **112 to 116**.

Most importantly, the new term does not improve the real pipeline score relative to the mass penalty already shipped.
On the independent, MSG-train-free real-score bench (434 molecules), the only surviving candidate arm changes MRR by
**−0.00005** versus the existing penalty (95% paired-bootstrap CI **−0.00411 … +0.00430**). The pre-registered weight
is also negative there (**−0.00176**). A positive proxy-hard-bench result did not reproduce on the pipeline's own
`fused_score`, so there is no defensible notebook patch.

**Notebook unchanged; no old/new patch issued. No Kaggle, web, push, or submit actions; no NIST data.**

---

## 1. Prior-art check and exact question

The initial `HANDOFF.md` grep found related negative results, but not this exact test:

- the plain 8.5 ppm window lost 0.010 (line 986);
- adding an uncalibrated `mass_ppm` channel to the full-window RR8 rail was flat (lines 2333–2347);
- p514 already computes `ppm=(exact_mass-neutral_mass)/neutral_mass` and ships a coarse mass penalty with
  `MASS_CENTER=-1.5`, free through 3 ppm, capped at 8 ppm and weight 0.15 (`p514/.../c11.py`). It is added to the
  CUSTOM candidate score in `c12.py`.

Therefore the open question was specifically: **does a globally recalibrated Gaussian add anything over that existing
mass layer?** Comparing only against “no mass term” would overstate the idea, so replacement of the shipped penalty is
the primary comparison below.

The 12-03 ICE/GL board results were noted. No ICEBERG/GLACIER score or weight arm is used in this mass experiment;
those results neither support nor refute mass calibration.

## 2. Methods

### 2.1 Deployable global correction (not a truth-formula oracle)

For each molecule, precursor-derived neutral mass is the median over the ten test adducts. With the pipeline's sign
convention,

```text
raw_ppm     = (candidate_mass - raw_target) / raw_target * 1e6
target_corr = raw_target * (1 + centre_ppm * 1e-6)
corr_ppm    = ((1 + raw_ppm*1e-6)/(1 + centre_ppm*1e-6) - 1) * 1e6
log L       = -0.5 * (corr_ppm / sigma)^2
```

The centre is the median **truth** raw ppm on fit molecules only. Its negative sign means the observed precursor
neutral mass is systematically high. The Gaussian width is `1.4826*MAD` on corrected fit errors. This is the global
alternative allowed by the task; a per-molecule calibrator using the truth formula was not used as ranking evidence,
because that formula is unknown at deployment.

The fixed weight `w0` makes the Gaussian log-likelihood at 8 ppm equal to the shipped penalty's −0.15 cap:

```text
w0 = 0.15 / (0.5 * (8 / sigma)^2)
```

`4*w0` was the only sensitivity arm taken to the independent real-score confirmation. No further weights were tried
there.

### 2.2 Train population and decoys

- `data/train.parquet`: Enveda libraries (`enveda-180`, `enveda-np-examples`), `instrument_type=timsTOF`, ten test
  adducts, valid neutral mass and formula mass.
- **823,144 spectra / 179,943 molecules**. A deterministic SHA1 key split gives **144,009 fit** and **35,934 untouched
  evaluation molecules** (659,039 / 164,105 spectra).
- Decoys: the existing v2 pool (competition-train structures + COCONUT), no NIST and no trained model. The first
  20,000 sorted evaluation keys were used; 19,988 had a raw 10-ppm candidate, giving **2,816,692 decoy rows**.
- Error distributions and AUC score candidates on the **same raw 10-ppm list**, isolating the scoring change. Window
  counts are reported separately around the raw and corrected targets.

### 2.3 Leak-free ranking evidence

1. **Hard bench:** 590 timsTOF molecules, sanpier validation and not sanpier train; no GLACIER/ICEBERG. All 478 bench
   truths present in the original calibration fit were removed before refitting centre and sigma, leaving 143,531 fit
   molecules. Centre was unchanged; sigma became 0.969095. Base =
   `z(0.5*z(nn)+0.5*z(nn_ctrl)) + 0.5*z(pop)`. Secondary NP population: 2,342 molecules.
2. **Real pipeline scores:** 690 saved v66 SIM lists ranked by their actual `fused_score`, not a popularity proxy.
   `SIM_DETRAIN` removes the hidden structure's train flag. The primary population removes every truth in the
   MassSpecGym **train** fold, leaving **434** molecules. A stricter secondary population also requires sanpier
   validation membership (**n=40**). The Enveda-180 subsets have n=350 and n=33 respectively. No NIST data are used.
   The evaluated arm adds mass terms directly to `fused_score`; it does not invoke ICEBERG or GLACIER.
3. All intervals are **10,000 paired molecule bootstraps**, seed 20261203. Confirmation was fixed before reading the
   real-score result: `4*w0` had to beat the shipped penalty on MSG_NOT_TRAIN with CI lower bound >0, remain positive
   on STRICT, and not lose to the raw Gaussian. It failed the primary gate.

## 3. Train results: calibration helps error, not window size

The molecule-fit centre is **−2.005341 ppm**; the spectrum-weighted alternative is −1.878263 ppm. Robust Gaussian
`sigma=0.969232 ppm`; central-RMS and full-standard-deviation estimates are 1.042 and 1.041 ppm. These molecule-median
statistics should not be compared row-for-row with HANDOFF's older spectrum-level summary.

### 3.1 Untouched evaluation errors

| quantity | raw truth | corrected truth | raw decoys | corrected decoys |
|---|---:|---:|---:|---:|
| n | 35,934 | 35,934 | 2,816,692 | 2,816,692 |
| signed median, ppm | −2.0075 | −0.0022 | −1.9596 | +0.0457 |
| median absolute error, ppm | 2.0165 | **0.6487** | 2.8282 | **1.4964** |
| p90 absolute error, ppm | 3.2015 | **1.6478** | 8.2474 | 8.5134 |
| p99 absolute error, ppm | 4.0719 | **2.9584** | 9.8203 | 11.6013 |
| within 1 ppm | 15.37% | **69.50%** | 9.09% | 40.20% |
| within 3 ppm | 85.55% | **99.05%** | 53.12% | 60.64% |
| within 6.6 ppm | 99.997% | 99.944% | 80.38% | 79.36% |
| within 10 ppm | 100% | 100% | 100% | 94.47% |

Corrected decoys may lie beyond 10 ppm because this table deliberately keeps the raw candidate list fixed; nothing is
silently dropped. AUC, defined as `P(|decoy error| > |truth error|)` with half credit for ties, improves from
**0.69302 to 0.70975**. Thus recalibration contains real signal, but it also moves many decoys toward the centre.

### 3.2 Recalibrating a hard window does not shrink it

| window | median decoys raw → corrected | mean decoys raw → corrected | truth coverage raw → corrected |
|---:|---:|---:|---:|
| 5 ppm | 68 → 70 | 97.40 → 100.75 | 99.955% → 99.765% |
| 6.6 ppm | 83 → 81 | 113.20 → 111.76 | 99.995% → 99.930% |
| 8.5 ppm | 99 → 100 | 128.81 → 128.96 | 99.995% → 100% |
| 10 ppm | 112 → **116** | 140.83 → 142.72 | 100% → 100% |

There is no consistent decoy reduction, and tighter windows trade away truth coverage. This independently disfavours
the “shrink the window” motivation even before ranking.

## 4. MRR: the existing mass layer already captures the gain

### 4.1 Leak-free timsTOF hard bench (n=590)

The Gaussian rows compare against the **shipped piecewise penalty**; the shipped row itself is shown against no mass
term.

| order | MRR@25 | ΔMRR (reference) | 95% CI (reference) | rank-1 fixed/broken |
|---|---:|---:|---:|---:|
| base, no mass term | 0.633614 | — | — | — |
| shipped piecewise penalty | 0.640237 | +0.006624 (base) | +0.002851 … +0.011269 | 5 / 0 (base) |
| corrected Gaussian, `w0` | 0.641445 | +0.001208 (shipped) | −0.000443 … +0.003460 | 1 / 0 (shipped) |
| corrected Gaussian, `4*w0` | 0.654554 | **+0.014316** (shipped) | **+0.008452 … +0.021078** | 13 / 0 (shipped) |

The stronger RR8 proxy tells the same story: shipped penalty 0.798961 versus `4*w0` 0.809302, an increment of
+0.010341 [+0.004155, +0.017016]. At the pre-registered `w0`, however, the strong-rail replacement gain is only
+0.000540 and its CI crosses zero. On the NP secondary population, `w0` replacement is slightly negative (−0.000191).
These proxy results motivated exactly one independent confirmation of `4*w0`; they were not treated as deployable
evidence by themselves.

### 4.2 Independent real `fused_score` confirmation (MSG_NOT_TRAIN, n=434)

| score | MRR@25 | ΔMRR vs shipped | 95% CI | fixed/broken | improved/worsened |
|---|---:|---:|---:|---:|---:|
| base, no mass term | 0.556123 | — | — | — | — |
| shipped piecewise penalty | 0.563522 | +0.007399 vs base | +0.002739 … +0.013109 | 4 / 0 vs base | 13 / 0 vs base |
| corrected Gaussian, `w0` | 0.561759 | **−0.001764** | −0.004718 … +0.000066 | 0 / 1 | 1 / 4 |
| corrected Gaussian, `4*w0` | 0.563472 | **−0.000050** | −0.004112 … +0.004297 | 1 / 1 | 4 / 5 |
| raw Gaussian, `4*w0` | 0.556290 | −0.007232 | −0.014286 … −0.000845 | 1 / 5 | 4 / 13 |

The corrected arm beats the **raw** Gaussian by +0.007182 [+0.001153, +0.013996]. This is an important control:
recalibration is genuinely better than leaving the Gaussian uncentred, but it merely recovers the performance of the
existing coarse penalty rather than improving it.

Subset checks do not reverse the decision:

- Enveda-180 MSG_NOT_TRAIN (n=350): `4*w0` versus shipped **+0.001688**, CI −0.001645 … +0.006450.
- STRICT MSG_NOT_TRAIN + sanpier validation (n=40): **+0.007500**, CI 0 … +0.019167, two improved and zero worsened.
- Enveda-180 STRICT (n=33): **+0.005051**, CI 0 … +0.015152.

The small strict subsets are directionally favourable but underpowered and have CI lower bounds at zero. They cannot
override the larger real-score population, whose point estimate is negative and whose pre-registered gate failed.

## 5. Decision and limits

1. **Calibration is not the bottleneck.** It centres truth error and improves AUC, but also concentrates decoys around
   the same centre and does not shrink candidate counts.
2. **The proposed term is not additive to p514.** The existing mass penalty itself improves the real score by +0.0074
   over no mass term. Corrected Gaussian does not improve on that existing layer.
3. **The positive proxy result is non-transferring.** `4*w0` wins on the hard bench but is exactly flat on the actual
   pipeline score (four improvements versus five worsenings). This is another instance of offline reranker gains not
   transferring; it is not evidence for a submission.
4. **Mass cannot separate same-formula isomers.** Those dominate the remaining ranking errors, further limiting the
   possible benefit of a better ppm likelihood.
5. **No truth-formula fragment oracle was used to rescue the idea.** A per-molecule calibrator requiring the true
   formula would not be deployable without a separate, validated formula-inference step.

**Final decision: NO-GO for global recalibration + Gaussian on p514-kz. Keep the existing mass penalty and the 10 ppm
candidate window. Do not build a notebook variant.**

## 6. Artifacts and reproduction

All new files are under `analysis/deepseek/`:

| file | contents |
|---|---|
| `masscal_train.py` | train split, correction, truth/decoy distributions, AUC and candidate-window counts |
| `masscal_bench.py` | bench-truth-excluded refit and paired hard-bench MRR/bootstrap comparisons |
| `masscal_sim.py` | fixed `4*w0` confirmation on real v66 `fused_score`, MSG and sanpier filters |
| `work/masscal/train_summary.json` | complete distribution and window numbers |
| `work/masscal/train_molecules.parquet` | molecule-level raw/corrected errors used for exclusion refits |
| `work/masscal/bench_summary.json` | every hard-bench arm and replacement comparison |
| `work/masscal/sim_summary.json` | every real-score population and paired comparison |

```text
py -3.11 -B analysis/deepseek/masscal_train.py
py -3.11 -B analysis/deepseek/masscal_bench.py
py -3.14 -B analysis/deepseek/masscal_sim.py   # 3.14 supplies RDKit here
```

All three scripts pass `py_compile`. `kaggle/p514-kz/casmi26-p514-kz.ipynb` was not modified.
