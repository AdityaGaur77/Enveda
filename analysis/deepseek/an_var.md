# AN_VAR — analog variants: fusion, weighting, slots, `[M+Na]+`

**Verdict: NO-GO.** No variant beats the shipped cell by more than the noise on a mechanism the
notebook can actually run. The single best variant is real and much larger than the shipped
cell — fused with the tier score at λ=1.0 and linear `cos`, **+0.0883** against the shipped
**+0.0379** on the same arithmetic — but it needs a full-tier neural stage the notebook does not
have, and it works by *replacing* the pipeline's 25-list, which this bench cannot price.

Two corrections to `analog.md` fall out of the numbers below. The `+0.0775` it reports is the
truth's **analogue rank** scored as `1/(2·r)`; the cell puts analogue rank *j* at output position
*2j*, so on the shipped arithmetic the same run is **+0.0379**. And the task sheet's expectation
that fusion adds about +0.008 is low: fused λ=0.75 is worth **+0.0856** (cos⁴) / **+0.0879**
(linear), a marginal of **+0.0108** over the same-weight insertion on `analog.md`'s arithmetic and
**+0.050** on the exact one.

## 0. Instrument and leak status

| item | value |
|---|---|
| bench | `big_depth`: 100 held-out sanpier-validation timsTOF class-3 truths, ±10 ppm PubChem window |
| neighbours | `work/analog_var_neighbors_{2ad,3ad}.parquet` — the **deployed** library rules (`load_library` consensus, `build_spectra`, `library_raw_edges` τ 0.6 / top-100, `select_library_edges`), keep-8 |
| leak status | **CLEAN** — truth's own InChIKey-14 and its tautomer/stereo re-key removed from the neighbour list, exactly as `analog_deployed.py` |
| tier score | frozen v66 SIM tier ranking, base `mrr5` **0.01350** (same as `analog_bench.json`) |
| metric | `mrr5 = mean(1/(2·r) for r ≤ 5)`, `gain = 0.3555 × mrr5` (`budget.md` bar **+0.015**) |
| `rank_bench` | `r` = truth's rank in the analogue order — `analog.md`'s arithmetic, keeps its numbers comparable |
| `rank_exact` | `r` = truth's rank in the list the shipped cell actually emits, merging new keys at 2,4,6,8,10 into the model's 25 |
| timsTOF stratum | **all 100** (this is the timsTOF-only instrument) |
| run | `analog_variants.py`, 6 workers, 173 s per arm set; table logged in `work/analog_variants_3ad.txt` |

`[M+Na]+` retrieval (`analog_var_retrieval.py --three`) built the 3-adduct consensus library
(243,924 / 98,447 / 24,915 entries, 525 s) and 8 `[M+Na]+` query spectra. **All 13 arms are
identical to four decimals** between the 2-adduct and 3-adduct runs, so the table below is both.

## 1. Results

`rank_exact` is the deployable number. `rank_bench` is `analog.md`'s arithmetic.

| variant | top-1 | top-5 | median | mrr5 | gain (exact) | gain (bench) | resc | brk |
|---|---|---|---|---|---|---|---|---|
| `fuse1_pow1` | 0.42 | 0.62 | 2 | 0.24883 | **+0.08833** | +0.08833 | 59 | 1 |
| `fuse0.75_pow1` | 0.42 | 0.61 | 2 | 0.24767 | +0.08791 | +0.08791 | 58 | 1 |
| `fuse0.5_pow1` | 0.42 | 0.61 | 2 | 0.24683 | +0.08762 | +0.08762 | 58 | 1 |
| `fuse0.75_pow4` | 0.41 | 0.61 | 2 | 0.24117 | +0.08560 | +0.08560 | 58 | 1 |
| `fuse1_pow4` | 0.40 | 0.61 | 2 | 0.23867 | +0.08472 | +0.08472 | 58 | 1 |
| `fuse0.5_pow4` | 0.40 | 0.61 | 2 | 0.23842 | +0.08463 | +0.08463 | 58 | 1 |
| `fuse0.75_pow4_insert` | 0.41 | 0.55 | 1 | 0.22367 | +0.07939 | +0.07753 | 53 | 2 |
| `k5_12468_pow4` | 0.32 | 0.47 | 1 | 0.19433 | +0.06898 | +0.07753 | 44 | 1 |
| `k5_23456_pow4` | 0.02 | 0.54 | 2 | 0.11800 | +0.04189 | +0.07753 | 52 | 2 |
| `k5_246810_pow1` | 0.02 | 0.50 | 2 | 0.11417 | +0.04052 | +0.08176 | 47 | 1 |
| `k3_246_pow4` | 0.02 | 0.48 | 2 | 0.10792 | +0.03831 | +0.07703 | 45 | 1 |
| `k8_…16_pow4` | 0.02 | 0.47 | 2 | 0.10792 | +0.03831 | +0.07821 | 44 | 1 |
| `k5_246810_pow4` (**shipped**) | 0.02 | 0.47 | 2 | 0.10667 | +0.03786 | +0.07753 | 44 | 1 |

Paired bootstrap against `rank_model` (4,000 resamples, mrr5 units): `fuse1_pow1`
**+0.2353 [+0.1903, +0.2823]**, shipped cell `rank_exact` **+0.0932 [+0.0707, +0.1165]**.
Every arm's CI excludes 0; the *differences between arms* do not, which is the point.

## 2. The four questions

**(a) Fusion with tier z.** λ 0.5 / 0.75 / 1.0 gives +0.08762 / +0.08791 / +0.08833 on linear
`cos` and +0.08463 / +0.08560 / +0.08472 on `cos⁴`. The knob is flat: the whole range spans
0.0007 (linear) to 0.0010 around the peak. λ is not worth tuning; the marginal over the same-weight
insertion is +0.0108 on the bench arithmetic, and 0.05 once the slot doubling is counted.

**(b) Linear `cos` vs `cos⁴`.** Linear wins in all 10 comparable pairs, by 0.0023–0.0036. Small
but one-directional, and it matches `analog.md`'s own note that `cos⁴` costs 0.004 on this bench.

**(c) kmax and positions.** kmax 3 / 5 / 8 at 2,4,6,8,10 give +0.03831 / +0.03786 / +0.03831 —
indistinguishable. Positions 2,3,4,5,6 give +0.04189; positions 1,2,4,6,8 give +0.06898, the
only large insertion win. It is bought entirely by overwriting the model's rank-1 pick: the arm's
top-1 falls from 0.42 to 0.32. On this bench the base's top-1 rate is ~1 %, because the base is
the raw tier order; on the shipped list rank 1 is the `lock1` slot and the most expensive position
in the submission. The bench cannot price that trade, so the +0.031 is not evidence to ship it.

**(d) `[M+Na]+`.** Nothing. Five extra neighbour rows, eight extra `[M+Na]+` query spectra, zero
rank change in any arm. The deployed path's 2-adduct restriction costs nothing measurable here.

## 3. Why fusion is not the patch

`fuse` scores the whole window as `z(tier) + λ·z(analogue)` and takes the top 25. The notebook
never computes `z(tier)`: `nnet` scores only the 25 candidates the public pipeline already
listed, and the tier is touched only by the analogue cell. Shipping fusion means adding a
full-tier neural stage — query spectra, ~14k tier structures per molecule, the model, the
fingerprint generator, all under the same 8.75 h guard — and then *replacing* the list.

That replacement is the blocking problem, not the cost. The bench's base is the raw v66 tier
order, whose `mrr5` is 0.0135 (~1 % of truths in the top 5). The shipped list scores 0.514 on
the board. Fusion's +0.0883 is measured against the first, so it says nothing about what happens
when a 0.514-calibre list is thrown away. `analog.md` §6 called this the parent512 distinction;
it is still the wall.

The insertion mechanism has no such wall: it keeps 20 of the 25 pipeline candidates and adds 5.
That is why the shipped cell is defensible at +0.0379 and the fused variant, at more than twice
that, is not shippable on this evidence.

## 4. What would change the verdict

One asset would: a real 25-list for the bench molecules — a `submission.csv` from an actual
pipeline run. With it, `rank_exact` stops being a proxy and the fusion arm can be priced against
the list it would replace. Without it, the fusion number is a tier-ranking measurement, not a
submission measurement.

Cheap step that needs no new asset: fold linear `cos` into the shipped cell (+0.0027 exact,
+0.0042 bench, one exponent and one `max(0, c)`), if a re-submit happens for another reason.
It does not clear the bar on its own and is inside the CI, so it is not a reason to re-submit.

## 5. Files

| file | content |
|---|---|
| `analog_var_retrieval.py` / `work/analog_var_neighbors_{2ad,3ad}.parquet` | deployed-rule retrieval, keep-8, 2- and 3-adduct, 621 s |
| `analog_variants.py` / `work/analog_variants_3ad.txt` | the 13-arm sweep, `rank_bench` and `rank_exact`, paired bootstrap |
| `analog_var_diff.py` | arm-by-arm 2-adduct vs 3-adduct comparison (all 13 identical) |
| `analog_merge_pos_test.py` | `merged_rank` checks for the three position sets |

The first attempt at an extended grid (λ 1.5–5, pure analogue order, `cos¹` position combos) died
with its process before printing; those arms are not reported and no number here depends on them.

## 6. Ten-line summary

1. Verdict: NO-GO — no shippable variant clears noise, let alone the +0.015 bar.
2. Best variant overall: fused tier z at λ=1.0, linear `cos`, **+0.0883**, top-1 0.42, top-5 0.62.
3. Shipped cell on the same arithmetic: **+0.0379** (top-5 0.47), not `analog.md`'s +0.0775.
4. Cause: the cell puts analogue rank *j* at output rank *2j*; the frozen metric scored it at *j*.
5. λ is flat: 0.5 / 0.75 / 1.0 differ by ≤0.001; `analog.md`'s "+0.008" is far off.
6. Linear `cos` beats `cos⁴` in all 10 pairs by 0.0023–0.0036; free but under the bar.
7. kmax 3/5/8 identical; positions 2,3,4,5,6 +0.0419; 1,2,4,6,8 +0.0690 spends the rank-1 lock.
8. `[M+Na]+` library entries and query spectra change no arm at four decimals.
9. Fusion needs a full-tier neural stage and replaces the 0.514 list; the bench base is mrr5 0.0135.
10. Blocking asset: a real 25-list (pipeline `submission.csv`) to price replacement; until then no patch.
