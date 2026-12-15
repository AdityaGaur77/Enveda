NO-GO

# T16_NEWB — every cut before cell 41, and what it actually costs on r5 clean

Read: `BRIEF_1213.md` (incl. the 19:00Z update), `antialgorithm/SKILL.md`, `TASK_T16_NEWB.md`,
`absent.md`, `arms.md`; all 43 cells of `kaggle/p531wcap/casmi26-p531wcap.ipynb` (cell 37 decoded from
`_E160_CELL35_Z`), the 8 embedded modules of cell 7, and the pinned pipeline it re-executes
(`work/frozen_cells/f00..f58.py`, 58 cells).

**Verdict.** The only cut before cell 41 that can change *membership* of the 25 (rather than the order
inside it) is the top-25 truncation itself. On r5 clean it binds on 4-6 of 116 lists, but the nearest truth
it holds back sits at **rank 44.8** (corrected for the sampling thinning of §1b) and at **neural rank 82**
of its pool, while every knob that can admit a candidate reaches at most rank 28 — so the ceiling of any
one-line admission change is **+0.0000 units**, and even a perfect 2-list fix would be +0.0007 board. The
one mass gate that could keep a truth out of an insert (`EXTLIB_MAX_PPM`) gates exactly one structure, on a
list whose truth is already at rank 10. Everything else that looks like a cut is a rerank (cannot change
membership), an overlay that inserts at rank 1-2 and evicts slot 25 (so it can only move a truth *down*),
or a pool-content limit that `absent.md` already sized at NO-GO with CIs. Both one-line cuts with a
non-zero ceiling are priced in §3 and both die: one at −0.085 units with 0 fixes and p_ge 1.000 against
matched jitter, the other at 0.0000 measured with a single-list ceiling of +0.008 board *and* a
structural rank-1 hazard. No rank-1-safe cut in the notebook has a non-zero ceiling.

---

## 1. The r5 clean bench, in one table

116 lists, r5 proxy order `nn + 0.25·z(pop)` of `n1_leakfree.load_lists` (58 scored at depth 300, 19 at
1000, 34 in full — see §1b). Base = **37.881 rr units, MRR 0.3266** in-sample, **36.813 expected** after the
depth correction. The level is not comparable to the board (the proxy lacks five shipped channels); only its
deltas are used, and every delta is priced against the in-sample base.

| truth position | lists, as ranked in the scored sample | lists, depth-corrected to the full pool (§1b) |
|---|---:|---:|
| rank 1 | 31 | 31 (rank 1 is invariant under thinning) |
| ranks 2-5 | 14 | 12 |
| ranks 6-25 | 13 | 13 |
| — of which ranks 21-25 | 2 (`HZSPPSAESSMSNY` 23, `ZOVRTIPCNFERHY` 24) | 0 (both correct to ≈45) |
| ranks 26-50 | 1 (`GEKLDGQKEZAPFZ` 37) | 2 (`HZSPPSAESSMSNY` 44.8, `ZOVRTIPCNFERHY` 46.9) |
| ranks 51+ | 3 (96, 100, 639) | 4 (`GEKLDGQKEZAPFZ` → 241; the other three → 102, 115, 1273) |
| not in the scored set | 54 | 54 |

**The task's question, answered: 1 truth sits at in-sample rank 26-50 and 2 after the depth correction; the
nearest is at 44.8, and none of the three is inside the reach of any knob (max reach: rank 28).**

- **The three nearest below-cut truths are at corrected ranks 44.8, 46.9 and 241** — not 26, 27, 28. Every
  knob in the notebook that touches the cut reaches at most 3-5 places past it (`rescue=3` fills slots
  23-25 from the outsider pool, `rescue=5` slots 21-25, `ANALOG_SLOTS` inserts at 2/4/6), and the two
  rescuable outsiders are also far down the score the rescue sorts on: `HZSPPSAESSMSNY` is **neural rank
  82** of its pool, `ZOVRTIPCNFERHY` **279**, `GEKLDGQKEZAPFZ` **99**. A neural-sorted rescue of 3 or 5
  slots cannot see any of them.
- **Ceiling of an admission-only cut**, measured on the first ranks the cut holds back: **0.0000 units**
  for a 3-slot or 5-slot promotion in both the in-sample and the corrected ranking (nothing at 26-28;
  the nearest is 44.8). Even a hypothetical knob that reached those two truths and nothing else is
  `2 × 1/25 = 0.08 units = 0.0007 board points` on 116 lists — an order of magnitude inside the tie band.
  So the cut idea fails on **magnitude**, not only on reachability; no one-line change in the notebook
  can be worth more than ~0.001 board no matter how it is tuned.
- In-sample the cut looks gentler than it is: `GEKLDGQKEZAPFZ` at 37 is `0.2172` below slot 25 — 8× the
  median slot-25/26 gap of `0.0271` (q10 0.0042) — and it is the *only* in-sample list in 26-50, while the
  honest correction moves 3 lists behind the cut. That is the strongest form of this bucket, and it is
  still unreachable. The correction also pulls two truths *toward* the line (`ASRLBLHATMXGPC` 3 → 14.3,
  `ACRSCWSDSPDOCV` 11 → 20.6), so the honest 6-25 band is denser near slot 20-25 than the sample shows —
  which raises the harm of a tail overwrite (below) without creating any rescue.
- **Two structural facts about the list itself** (`work/t16n_surface.py`): **21/116** lists are shorter
  than 25 entries (9 of them ≤ 6 long), so on those there is no slot to evict and no tail to rescue; and
  **2/116** lists carry a duplicate InChIKey-14 inside the 25, which is the only in-list membership event
  in the whole pipeline (c14's dedup-then-fill, priced in the table below). Both bounds are small, and
  neither can move the metric by more than 1/25 on 2 lists.

### 1b. What the 54 "not in the scored set" are (caveat that bounds every number above)

`r5_score.py` builds the depth-d pool as a **deterministic random permutation prefix**
(`order = rng.permutation(n)[:depth]`), so the score files are a random *sample* of the pool, median
fraction **0.527** (p25 0.150):

| split | lists |
|---|---:|
| truth in the scored set, inside the top 25 | 58 |
| truth in the scored set, below 25 (37 / 96 / 100 / 639) | 4 |
| truth in the stored pool but outside the depth-300/1000 sample | **41** |
| truth not in the pool file at all | **13** |

So the "absent" bucket is **not** 54 lost candidates: it is 41 unmeasured + 13 genuinely not in the pool
(and `r5_clean150.truth_in` agrees — 103 present, 13 absent). Because the sample is a uniform thinning, an
in-sample rank *r* out of `n = f·pool` drawn rows has expected full-pool rank `R = (r − 1)/f + 1`. The 41
unmeasured lists stay a blind spot: nothing in the sample says where those truths sit, only that there are
41 of them (`absent.md` prices that bucket at +0.0048 deployable, and its own size is why).

Correcting the measurable ranks (`work/t16n_corrected.py`):

| | in-sample | corrected |
|---|---:|---:|
| expected units | 37.881 | **36.813** |
| truths in 26-50 | 1 | 2 (44.8, 46.9) |
| truths the 25-cut loses | 4 | 6 |
| truths at ≤25 in-sample but >25 corrected | — | 2 |
| truths at >25 in-sample but ≤25 corrected | — | **0** |

The zero in the last row matters: no truth that the sample put below 25 is moved *inside* the 25 by the
correction, so deeper sampling can only add truths to the lost bucket, never remove one. The 34 lists whose
pool fits the depth are unaffected by any of this.

And the size of the correction is itself the finding: **1.07 rr units** of sampling bias — 12× the largest
cut delta measured anywhere in this report (−0.085) and 3× the entire tie band. Any cut whose true price is
a few hundredths of a unit is simply not resolvable on this bench; the only cuts that can be judged here
are ones whose *reach* or *magnitude ceiling* rules them out before measuring, which is exactly what §4
does.

### 1c. Where the pool's mass window actually is

Candidate exact mass (RDKit `ExactMolWt`) vs `spectra['neutral']` — the identical formula the notebook
uses at cell 14, decoded line 392 (`ppm = (mass - nm)/nm·1e6`):

| quantity | value |
|---|---|
| per-list max abs(ppm) of any pool candidate | med **0.07**, p90 1.47, max **16.36** |
| lists whose entire pool is inside ±10 ppm | **115 / 116** |
| pool rows in the 10-30 ppm band | 20 (all in one list) |
| pool rows above 30 ppm | 0 |
| truth abs(ppm) | med **0.07**, q75 0.23, q90 0.92, max **16.36** |
| truths above 10 / 15 / 30 ppm | **1 / 1 / 0** |

The single 16.36 ppm list (`JPYBMONFRHSCPI`, pool = 20 rows, none within 10 ppm) is the signature of the
documented **30 ppm fallback when the 10 ppm window is empty** — the fallback already fired and the truth
is at **rank 10**. Mass is not losing anything to the window.

---

## 2. Cut inventory — before cell 41, and can the truth be lost there

Cells 2-40 of `casmi26-p531wcap` plus the pinned 0.465 pipeline it runs. **Line numbers for cells 3-40 are
lines of the decoded bodies** (`work/t16n_cells/cNN.py`; in the notebook those cells are 5-line stubs around
a lossless lzma/zlib blob, so e.g. "c8:20" is `RESCUE_SLOTS` inside cell 8's compressed V66AG body, and
"c37:297" is the truncation inside `_E160_CELL35_Z`). Only cell 2 is literal notebook text.
"membership" = the cut can add or remove a candidate from the 25; "order" = it can only move an existing one.

| cell:line | cut | threshold | can the truth be lost? |
|---|---|---|---|
| c2:12 → c8:20 | `CUSTOM rescue` → `RESCUE_SLOTS['CUSTOM']` | 0 | **membership**: the only lever that admits below-cut candidates. Priced in §3.1: fix 0, hurt 2. |
| c2:18 | `OUTSIDERS_PER_MOLECULE` (fed to `outsiders.collect(per_molecule=20, max_checks=30)`) | 20 | membership, but only reachable through the rescue or a K14 dedup hole. Dedup holes exist on **2/116** lists. |
| c2:48 | `MASS_CENTER, MASS_FREE, MASS_FULL, MASS_W` | -1.5, 3.0, 8.0, 0.15 | order only (mass prior, ranks 2-25). Truths sit at ppm ≈ +0.07, i.e. 1.57 from the centre — inside `MASS_FREE`, so they pay nothing. |
| c2:49-50 / c14:385-403 | `MASS_LEAD_OFF, MASS_LIB_TAU` + `MASS_PEN/MASS_PPM` table | 5.0 / 0.90 | order only; needs `library_max` (absent from r5). |
| c15:143-150 | v8 mass rank-1 rule: leader >5 ppm off centre + lib <0.90 → promote a runner within 3 ppm | 5.0 / 3.0 | **moves rank 1**. Never fires on the truth's leader here (truth |ppm| ≤ 0.92 for 90 % of lists). Not a rescue, and rank-1 moves are the exhausted space. |
| c2:53-58, c18:418-462 | ExtLib overlay: `EXTLIB_TAU` .80, `TIER2_TAU` .72, `EXTLIB_K`=4 fragments, `EXTLIB_MAX_PPM` | 0.80 / 0.72 / 4 / **15.0** | inserts at rank 1/2 and truncates at 25 (`new_smis = (...) [:25]`, c18:470-488) ⇒ **can only evict slot 25**, never rescue. The 15 ppm gate is the one place a truth is *kept out* of an insert; see §3.2 (1 list, ceiling +0.008). |
| c2:62, c17:88 | dual-mode mass sync `DUAL_MODE_MAX_PPM` (spread cap 25) | 3.0 | rewrites the neutral mass ⇒ can move the whole window. 0 truths sit in the 3-25 ppm band with an opposite-mode partner, so it cannot be the loss. |
| c2:67-75 | N-1c network `N1C_TAU`, `N1C_DL1_LIB_K` | 0.60 / 5 | order only (needs ≥6 matched peaks). |
| c2:89-97 | APRIOR `APRIOR_LAM/GAMMA/KEEP1` | 0.5 / 1.5 / True | order, rank-1 locked. |
| c2:101-113 | UNIQ `TAU_OWN`, `TAU_SINK`, `MAX_REFS`, `FP_TOP` | 0.60/0.85/48/3 | order/sink — demotes duplicates *inside* the list, never removes. |
| c2:120-124 | NPX `ALT_DEPTH`, `ALT_MIN`, `LEAD_MAX` | 5 / 0.60 / 0.02 | order only. |
| c14:242-244 | K14 dedup + outsider fill, `_ord = argsort(ppm_err - 1e-7·pop)` | 20 fill slots | membership, but fires only where a K14 dup frees a slot: **2/116** lists. Metric identity *is* the K14, so a dedup can never lose the truth as scored. |
| c22:25 / c22:131 | UNIQ fingerprint runner `PPM = 10.0`, `tol = M·PPM·1e-6` | 10.0 | scoped to duplicate rank-1 claimants only. |
| c33:9-12 | analog channel `ANALOG_ON`, `ANALOG_DIRECT_TAU`, `ANALOG_SLOTS` | 0.80 / (2,4,6) | **inserts** ranked analogs at ranks 2, 4, 6 ⇒ each insert evicts a tail slot (the only post-pool way a listed truth can be pushed *out*, and it needs the truth at ranks 21-25; 2/116 lists live there). Never a rescue. |
| c37:19 | `_LIB_GUARD` rank-1 shield | 0.825 | order; strictly protects rank 1. |
| **c37:297, 722, 801, 737** | **`_cands[:25]`, tail kept as `_cands[25:]` and never promoted** | **25** | **the admission cut.** 4/116 truths sit below it in-sample, **6/116** after the depth correction; the three nearest are at 44.8, 46.9 and 241 (§1). |
| c37:324 | `_an2_elig[:round(0.5·len)]` AN2 rank-2 insert | half the eligible lists | **evicts slot 25** — can only hurt membership. Can never rescue. |
| c37:567 | `if len(_vrecs48) >= 16: break` | 16 | evidence/boost feature only. |
| c37:820 | `min_covered=2` in the ICE/GL fused rerank | 2 | order only (the fused set is the same 25). |
| c37 (`_rows[:32]`) | spectra rows used per molecule | 32 | evidence coverage; the truth's rank is unaffected if it is in the list. |
| c37 (`_left_s < 240`) | skip scoring in the last 4 min of the rerun | 240 s | time-dependent, leaves lists un-reranked (rank unchanged, not lost). |
| c2:19-22, c8 budgets | `TIME_GUARD_HOURS` 7.5, per-stage `*_SESSION_S` | — | whole-stage skip; the board run finished inside it, price 0. |
| pinned f32 `CFG.PPM_WIN/PPM_FALLBACK`; engine-1 window in `FROZEN_B64` | pool mass window | **10 / 30 fallback** | measured: 115/116 pools entirely inside 10 ppm, the 1 exception is the fallback case, truth at rank 10 ⇒ widening recovers 0. Not a notebook one-liner (inside the pinned blob / engine config). |
| pinned `PC_N1` 5000, tier windows, `gen_n_analog` 6, `gen_max_total` 150, `N_ANALOG` 80 | generation depth | — | `absent.md` R1: cap 60→500 admits every truth and moves **0** into the top 25 (+0.0000 exact). |
| pinned `CFG.MAX_PEAKS` 256, `INT_FLOOR` 0.002, `MZ_TOL` 0.01, `ENT_WEIGHT` | per-spectrum peak cleaning (`_clean` keeps the 256 most intense peaks above 0.2 % of base) | 256 / 0.002 | similarity only, and applied identically to query and reference: it can lower a cosine below a tau (a generation/insert effect) but it cannot remove a built candidate or move a rank. Zero measured effect on the 116 (all lists' truths already inside the pool). |
| pinned `TOPN` 25, `SIM_POWER` 3, `W1_PRIORS`, `SEEDS` (0-7) bag | engine-1 output width / scoring | 25 | the same 25-slot cut, re-stated inside the engine; the notebook takes `_cands` whole and truncates again at c37. |

Nothing in this table is a second admission lever. After the pool and the 25-slot cut, the remaining
stages either rerank the same 25 (c14 mass prior and dedup fill, c15 rank-1 rule, c37 FC/ICE/GL fusion),
insert at ranks 1-6 and truncate at 25 (c18 ExtLib, c33 analog channel, c37 AN2, c34 VT), or re-run
Engine 1 with a reordered analog list (`c19` P5 tail) — which changes *which* structures get generated,
not which of the built candidates survive. The tail of the answer list is never read back into it.

---

## 3. The two ideas, priced

### 3.1 `CUSTOM rescue=0 → 3` — the upstream V3 tail rescue

- **Cell 2, line 12** (`kaggle/p531wcap/casmi26-p531wcap.ipynb`)
  - old: `CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)`
  - new: `CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=3)`

  (`RESCUE_SLOTS = {'V3': 3, 'CUSTOM': int(CUSTOM.get('rescue', 0))}` — cell 8, decoded line 20 — turns it
  on; the rescue then lets outsiders compete for slots 23-25 *by neural score*, `consensus.rescue_tail`.)

- **Price (r5 clean, 116 lists, neural-sorted outsiders — the faithful selection):** fires 95 lists,
  **fix 0, hurt 2**, **−0.0851 units = −0.0007 MRR**; halves −0.043 / −0.042 (dead split — it is a
  systematic loss, not a coin flip). 2000-draw matched jitter (same fires, same 3 slots, random outsiders
  of the same size): null mean −0.0352, p95 −0.0051, **p_ge 1.000**. The two hurts are exactly the
  bench's only in-sample late-slot truths (`HZSPPSAESSMSNY` 23 → −0.0435, `ZOVRTIPCNFERHY` 24 → −0.0417).
  Because both of those correct to ≈45 in the full pool (§1b), the real pipeline probably never lists them
  at all, so part of the −0.0851 may be sampling artefact; but `ACRSCWSDSPDOCV` corrects *up* to 20.6, i.e.
  inside the reach of `rescue=5`, so the harm has a real component too. The correction is the same order as
  the price in both directions: **the sign and the fix count (0) are the robust part, and both are bad.**
- **Why fix is 0 and not 1:** no below-cut truth is reachable by a neural-sorted tail. `GEKLDGQKEZAPFZ`
  (corrected rank 241) is at **neural rank 99** of its pool, `HZSPPSAESSMSNY` (44.8) at **82**,
  `ZOVRTIPCNFERHY` (46.9) at **279**; the rescue sorts the outsider pool by exactly that score and keeps 3.
  Deepening the outsider pool (10 or 20-deep draw) does not change the result — measured, identically
  −0.0851 with 0 fixes.
- **Risk:** evicts the last three places on 95/116 lists for a channel that cannot see the only
  below-cut truth; it also adds the outsider collection cost (20 structures × 116 molecules).

### 3.2 `EXTLIB_MAX_PPM 15.0 → 30.0` — the one mass gate a truth actually sits outside

- **Cell 2, line 58**
  - old: `EXTLIB_MAX_PPM = 15.0         # Candidate exact-mass sanity gate against query neutral mass`
  - new: `EXTLIB_MAX_PPM = 30.0         # Candidate exact-mass sanity gate against query neutral mass`

- **Price:** **0.0000 measured.** Exactly one truth on the whole bench is outside 15 ppm
  (`JPYBMONFRHSCPI`, 16.36 ppm) and it is **already listed at rank 10**: its 10 ppm pool window is empty,
  the documented 30 ppm fallback fired, and the structure the gate blocks is only the ExtLib *promotion*,
  not the listing. The ceiling, if that one structure were an ExtLib entry with ≥0.80 cosine and 4 matched
  fragments, is rank 10 → rank 1 = **+0.9 units on 1/116 lists = +0.008 board points**, exactly at the tie
  band and unverifiable from the repo (no ExtLib snapshot on disk). No other list has a truth in the
  15-30 ppm band (0/116).
- **It also fails the brief's rank-1 constraint structurally.** A tier-1 hit that is not already in the
  list is written at index 0 (`new_smis = ([match_smi, smis[0]] + rest)[:25]`, c18:477), so widening this
  gate can *create* a new rank 1 on exactly the lists it fires on. The task asks for cuts that recover
  truths "without moving rank 1"; this one is the only ppm knob with a non-zero ceiling and it is the one
  knob that can mint a rank 1. That is a second, independent reason to leave it alone.
- **Risk:** the gate is the only mass sanity check on an overlay that writes into the list; on 115/116
  lists the pool's *entire* content is inside 10 ppm, so a 16-30 ppm library structure is by construction
  a different formula from everything the pipeline kept — a high-cosine wrong-mass isomer would take a
  top slot, rank 1 included. Asymmetric, unquantifiable, and the upside is one list.

Both ideas die: one is measured dead on the only instrument the brief accepts, the other is measured at
0 and is rank-1-unsafe by construction. There is nothing to submit.

---

## 4. What would have to be true for a cut to pay here (and is not)

Two independent gates, and the cut clears neither.

**Gate 1, reach.** The metric is 1/rank over 25 slots, so an admission cut is worth `1/k` per list, where
`k` is the slot it fills. Every knob that can admit a candidate below the cut is a *fixed-size* tail
replacement — `rescue=3` overwrites slots 23-25, `rescue=5` slots 21-25, `ANALOG_SLOTS` inserts at 2/4/6 —
so the deepest it can ever reach is rank 28. The three nearest truths the cut holds back are at corrected
ranks **44.8, 46.9, 241**; their rank under the score the rescue sorts on is **82, 279, 99** of ~1000.
Not one of them is inside the reachable window, in either order.

**Gate 2, size.** Even a hypothetical knob that promoted exactly `HZSPPSAESSMSNY` and `ZOVRTIPCNFERHY`
into slots 23-25 and hurt nothing is `2 × 1/25 = 0.08 rr units`. The tie band is +0.008 board = **+0.93 rr
units on 116 lists**, i.e. ≈ **23 lists fixed into slot 25** (≈ 21 into slot 23) with zero hurts. The bench
has 6 below-cut truths in total, and 41 lists whose truth position is simply unknown. There is no version
of this idea, at any threshold, that is measurable against a +0.008 band.

So a cut only pays if the bench simultaneously had (a) ~20 lists with the truth just below the cut and
(b) a knob whose reach covers that gap — and the real content of those lists is in the pool-generation
bucket `absent.md` priced at NO-GO (generation cap 60→500 admits every truth and moves **0** into the top
25), not in any cut. The 13 not-in-pool lists are the same story from the other end.

## 5. Reproduce

```
set PYTHONIOENCODING=utf-8&& python analysis/deepseek/work/t16n_price.py      # pool truth ranks, buckets, 26-50 margin
set PYTHONIOENCODING=utf-8&& python analysis/deepseek/work/t16n_price2.py     # rescue 1/3/5 vs jitter, ppm bands
set PYTHONIOENCODING=utf-8&& python analysis/deepseek/work/t16n_rescue2.py    # rescue priced on neural-sorted outsiders
set PYTHONIOENCODING=utf-8&& python analysis/deepseek/work/t16n_corrected.py  # depth-corrected ranks, 36.813 units
set PYTHONIOENCODING=utf-8&& python analysis/deepseek/work/t16n_neuralrank.py # neural rank of each below-cut truth
set PYTHONIOENCODING=utf-8&& python analysis/deepseek/work/t16n_split.py      # 62 scored / 41 unsampled / 13 not in pool
set PYTHONIOENCODING=utf-8&& python analysis/deepseek/work/t16n_poolppm.py    # the pool's effective mass window
set PYTHONIOENCODING=utf-8&& python analysis/deepseek/work/t16n_surface.py    # K14 duplicates, short lists
```

Artefacts: `work/t16n_ranks.json`, `t16n_ppm.json`, `t16n_poolppm.json`, `t16n_absent_split.json`,
`t16n_corrected.json`, `t16n_rescue.json`, `t16n_rescue_neural.json`; decoded cells in `work/t16n_cells/`.

**Caveats.** (i) The r5 score files are a *random* depth-300/1000 subsample of the pool (median fraction
0.53); in-sample ranks understate full-pool ranks, which is why §1 carries a corrected column — the
correction is an expectation, not a measurement; it only ever pushes ranks *outward* (two truths move
from inside the 25 to outside it, none the other way).
(ii) The proxy order `nn + 0.25·z(pop)` lacks the shipped ICE/GL, ExtLib, AN2, FC and VT terms, so the
shipped lists' truth positions differ — but no shipped cell can add a candidate that the 25-cut never saw,
and the proxy is the leak-free instrument the brief mandates. (iii) `library_max`, ExtLib and VT snapshots
are not on disk, so the ExtLib gate in §3.2 and the cell-15 rank-1 rule are priced by ceiling, not by
measurement. (iv) Neither idea was run end-to-end: both prices are table-level, computed from the rank of
the truth in a fixed order, which is what a one-line cut change does.
