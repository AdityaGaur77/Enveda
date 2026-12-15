# ARMS - the 78-arm notebook mined for untried wins on the 0.514 base

Read: `ref_notebooks/p514/casmi26-0-514-what-moved-the-board-78-arms` (all 33 cells; the arms are the
25 k-char markdown table in cell 32, the pipeline is 26 code cells), `analysis/deepseek/work/p514_arms.md`
(the same table, machine-readable), `HANDOFF.md`, `analysis/deepseek/p514_diff.md`, and the code cells of
`kaggle/p514-kz/casmi26-p514-kz.ipynb`.

**Number key.** `base` / `score` / `-` = public board scores of ditygr submissions (base = the submission the
arm was applied to). `on kz` = whether the arm's winning value is already in the 0.514 base notebook. No number
here is a local estimate; every score is a Kaggle public score.

---

## Verdict

1. **All 78 arms are already run, and none was run on 0.512/0.514.** Every row has a ditygr submission ref and a
   public score; the bases span 0.435-0.511 over 29 fixed notebooks. The 0.512 (parent-spectrum) and 0.514
   (ICEBERG+GLACIER) steps were *new notebooks*, not arms, so the 0.514 code has never had a one-knob test.
2. **Of the five arms that gained more than +0.002, four are already in the 0.514 line or dead:**
   extlib `TAU 0.80` (baked), N-1c `LAM 0.35` (baked), `CUSTOM w_top/w_mid 0.25/0.75` (baked),
   engine-2 `GBM max_depth 7` (its engine is not in kz). The fifth, **`_AP_KEEP1 True -> False`**
   (+0.004 on 0.501; +0.001 on 0.498; +0.000 on 0.506), is the only live one: kz still has `_AP_KEEP1 = True`.
3. **There is one arm worth a 0.514 slot, not three.** The other 12 unbaked knobs all measured exactly 0.000 on
   their own base, 2 presets are dominated by the `CUSTOM` preset already used, 20 measured worse, and 34 edit
   cells/knobs that do not exist in kz. A tie is not evidence for a +0.002 ask.
4. **What the notebook says nobody ran:** arms **C7-C13** ("not results: they need a full run ... our commit-time
   run covers 12 real lists of 400") and **C46** (`DUAL_MODE_MAX_PPM 3.0 -> 5.0`, not submitted; its 12-list check
   was too small). The notebook records no exact change or score for C7-C13, so they cannot be turned into a
   one-line test here.
5. **The notebook's own unpicked idea is not a knob:** the 0.512 parent-spectrum evidence is absent from this
   pipeline, and the two have never been combined (+0.001 for the parent-spectrum step alone). That is a cell
   merge, not an arm; it is noted at the end, not proposed as one of the three.

---

## 1. Every arm, its score, and whether it is in the 0.514 base

Status: **baked** = winning value already in kz; **LIVE+** = unbaked and positive (the proposal);
**live0** = unbaked but measured exactly 0.000; **lost** = measured worse; **domin.** = a better preset is
already used; **retired** = the code the arm edits is not in kz; **n/a** = the arm's base value is not in kz.

| # | ref | base | score | delta | exact change | on kz | note |
|---|---|---|---|---|---|---|---|
| 1 | 59071343 | 0.511 | 0.511 | +0.000 | ``VT_CFG['NEURAL']`: popwenman's v80 scorer in the virtual tier` = off -> weight 0.15 | **baked** | v80 at 0.15 is kz's third VT scorer |
| 2 | 59025864 | 0.510 | 0.510 | +0.000 | ``VT_RULE` `kmax` (score inserts per molecule)` = 1 -> 2 | **live0** | tied 0.510; kz kmax 1 |
| 3 | 59025867 | 0.510 | 0.510 | +0.000 | ``VT_RULE` `c1` (margin for a rank-1 insert)` = 1.5 -> 1.25 | **live0** | tied 0.510; kz c1 1.5 |
| 4 | 58855330 | 0.509 | 0.506 | -0.003 | ``VT_RULE` `c` (margin for an insert below rank 1)` = 1.0 -> 0.75 | **lost** | cost -0.003; kz c 1.0 |
| 5 | 58925438 | 0.509 | 0.508 | -0.001 | ``VT_RULE` `c`` = 1.0 -> 1.25 | **lost** | cost -0.001; kz c 1.0 |
| 6 | 58967445 | 0.509 | 0.505 | -0.004 | `APRIOR absent-adduct log term` = x 1.0 -> x 0.5 | **retired** | term absent from kz APRIOR; lost -0.004 |
| 7 | 59025331 | 0.509 | 0.510 | +0.001 | ``VT_RULE` `kmax` (koushikrudra's lb-0-51-casmi2-kmax-1, run verbatim)` = 10 -> 1 | **baked** | kz kmax 1 |
| 8 | 58800522 | 0.506 | 0.506 | +0.000 | `APRIOR `APRIOR_KEEP1` (prior may change rank 1)` = True -> False | **live0** | same APRIOR keep1 knob, tied 0.506 |
| 9 | 58809192 | 0.505 | 0.505 | +0.000 | `APRIOR label-shift correction (adduct odds x test share / train share)` = off -> on | **retired** | label-shift term absent from kz APRIOR |
| 10 | 58757554 | 0.501 | 0.505 | +0.004 | `APRIOR `_AP_KEEP1` (prior may change rank 1)` = True -> False | **LIVE+** | the one proposal: +0.004 on 0.501 |
| 11 | 58688693 | 0.498 | 0.499 | +0.001 | `APRIOR `_AP_KEEP1` (prior may change rank 1)` = True -> False | **live0** | same APRIOR keep1 knob, +0.001 on 0.498 |
| 12 | 58700901 | 0.498 | 0.496 | -0.002 | `APRIOR `_AP_LAM` (weight of the adduct-pattern log-likelihood)` = 0.5 -> 1.0 | **lost** | cost -0.002; kz 0.5 |
| 13 | 58540277 | 0.495 | 0.491 | -0.004 | `network `_NNET_LOCK1` (D may change rank 1)` = True -> False | **lost** | cost -0.004; kz True |
| 14 | 58540511 | 0.495 | 0.494 | -0.001 | `network `_NNET_ARM`` = D -> C | **lost** | cost -0.001; kz arm D |
| 15 | 58540749 | 0.495 | 0.494 | -0.001 | `network `_NNET_ARM`` = D -> A | **lost** | cost -0.001; kz arm D |
| 16 | 58616764 | 0.495 | 0.495 | +0.000 | `arsen123 spectral-entropy rank-1 challenger after the overlay` = off -> on | **retired** | spectral-entropy cell absent from kz |
| 17 | 58617946 | 0.495 | 0.494 | -0.001 | `pablodiegoo neighbour-confidence edge weight + mass rule after the network` = off -> on | **retired** | neighbour-confidence rule absent from kz |
| 18 | 58676857 | 0.495 | 0.495 | +0.000 | `adityaraj0612 train-spectrum retrieval cell after the overlay` = off -> on | **retired** | 0.512 parent-spectrum cell absent from kz |
| 19 | 58141901 | 0.478 | 0.478 | +0.000 | `extlib overlay TAU` = 0.85 -> 0.90 | **n/a** | kz is already 0.80, so .85->.90 cannot be applied |
| 20 | 58141942 | 0.478 | 0.484 | +0.006 | `extlib overlay TAU` = 0.85 -> 0.80 | **baked** | kz TAU 0.80 |
| 21 | 58141943 | 0.478 | 0.478 | +0.000 | `POP_W, SPEC_W` = 0.12 -> 0.10 | **live0** | tied 0.478; kz 0.12 |
| 22 | 58151856 | 0.484 | 0.484 | +0.000 | `extlib overlay TAU` = 0.80 -> 0.75 | **live0** | tied 0.484; kz TAU 0.80 |
| 23 | 58151907 | 0.484 | 0.484 | +0.000 | `K_PEAKS` = 4 -> 3 | **live0** | tied 0.484; kz 4 |
| 24 | 58151919 | 0.484 | 0.484 | +0.000 | `LIB_TAU` = 0.90 -> 0.95 | **live0** | tied 0.484; kz 0.90 |
| 25 | 58314813 | 0.488 | 0.484 | -0.004 | `N-1c weight LAM` = 0.25 -> 0.50 | **lost** | cost -0.004; kz 0.35 |
| 26 | 58314934 | 0.488 | 0.488 | +0.000 | `N-1c edge threshold TAU` = 0.6 -> 0.5 | **live0** | tied 0.488; default is 0.6 |
| 27 | 58380172 | 0.488 | 0.492 | +0.004 | `N-1c weight LAM (rogersjohnson's l4-lam035, run verbatim)` = 0.25 -> 0.35 | **baked** | kz _NNET_LAM 0.35 |
| 28 | 58414476 | 0.488 | 0.490 | -0.002 | `N-1c weight LAM, on the 0.492 copy (delta vs 0.492)` = 0.35 -> 0.40 | **lost** | cost -0.002; kz 0.35 |
| 29 | 58078334 | 0.481 | 0.481 | +0.000 | `V8` = MASS -> BASE | **live0** | V8='BASE' tied 0.481; kz 'MASS' |
| 30 | 58078338 | 0.481 | 0.460 | -0.021 | `V8` = MASS -> RR | **lost** | cost -0.021 |
| 31 | 58078343 | 0.481 | 0.461 | -0.020 | `V8` = MASS -> BOTH | **lost** | cost -0.020 |
| 32 | 58224274 | 0.487 | 0.487 | +0.000 | `NP_PROMO_MARGIN` = 0.048 -> 0.030 | **retired** | NP_PROMO_MARGIN absent from kz |
| 33 | 58224276 | 0.487 | 0.487 | +0.000 | `LIB_HIT_GATE` = 0.75 -> 0.78 | **baked** | kz LIB_HIT_GATE 0.78 |
| 34 | 57340301 | 0.454 | 0.448 | -0.006 | `engine-2 GBM max_depth` = 6 -> 7 | **retired** | engine-2 GBM absent from kz |
| 35 | 57362608 | 0.454 | 0.445 | -0.009 | `engine-1 gen_n_analog` = 6 -> 12 | **lost** | kz p5tail asserts gen_n_analog 6; arm cost -0.009 |
| 36 | 57383924 | 0.456 | 0.450 | -0.006 | `engine-2 GBM max_depth` = 6 -> 7 | **retired** | engine-2 GBM absent from kz |
| 37 | 57421529 | 0.456 | 0.443 | -0.013 | `fpnet_full1 -> our retrain` = his -> ours | **retired** | FPNet retrain; absorbs code absent from kz |
| 38 | 57421532 | 0.456 | 0.438 | -0.018 | `fe_A / fpnet_0 -> our A retrain` = his -> ours | **retired** | FPNet retrain; absent from kz |
| 39 | 57438480 | 0.456 | 0.438 | -0.018 | `fe_A / fpnet_0 -> our A3 retrain` = his -> ours | **retired** | FPNet retrain; absent from kz |
| 40 | 57438483 | 0.456 | 0.432 | -0.024 | `fe_D -> our D1 retrain` = his -> ours | **retired** | FPNet retrain; absent from kz |
| 41 | 57474175 | 0.456 | 0.439 | -0.017 | `fe_A / fpnet_0 -> our A4 retrain` = his -> ours | **retired** | FPNet retrain; absent from kz |
| 42 | 57479970 | 0.456 | 0.432 | -0.024 | `fe_A / fpnet_0 -> our A6 retrain` = his -> ours | **retired** | FPNet retrain; absent from kz |
| 43 | 57895336 | 0.480 | 0.474 | -0.006 | `w_ours (retrained model weight)` = 0.5 -> 0.4 | **retired** | old neural ensemble; absent from kz |
| 44 | 57895828 | 0.480 | 0.474 | -0.006 | `w_ours` = 0.5 -> 0.3 | **retired** | old neural ensemble; absent from kz |
| 45 | 57895875 | 0.480 | 0.474 | -0.006 | `w_ours` = 0.5 -> 0.6 | **retired** | old neural ensemble; absent from kz |
| 46 | 57621953 | 0.466 | 0.444 | -0.022 | `NEURAL_WEIGHT / offset` = w050o3 | **lost** | cost -0.022 on the old neural rerank |
| 47 | 57621954 | 0.466 | 0.419 | -0.047 | `NEURAL_WEIGHT / offset` = w075o3 | **lost** | cost -0.047, the notebook's largest loss |
| 48 | 57622025 | 0.466 | 0.467 | +0.001 | `NEURAL_WEIGHT / offset` = w025o1 | **retired** | old NEURAL_WEIGHT/offset pipeline; absent |
| 49 | 57622027 | 0.466 | 0.446 | -0.020 | `NEURAL_WEIGHT / offset` = w025o10 | **lost** | cost -0.020 |
| 50 | 57682677 | 0.468 | 0.468 | +0.000 | `VARIANT` = V3 (V2 + 3-slot tail rescue) | **domin.** | V3 tied; CUSTOM +0.004 preset is used |
| 51 | 57682680 | 0.468 | 0.470 | +0.002 | `VARIANT` = V4 (ranks 2-25 neural weight 1.0) | **domin.** | V4 +0.002 < CUSTOM +0.004 preset |
| 52 | 57682684 | 0.468 | 0.472 | +0.004 | `CUSTOM w_top, w_mid` = 0.25, 0.75 | **baked** | kz VARIANT='CUSTOM' 0.25/0.75 |
| 53 | 57682687 | 0.468 | 0.466 | -0.002 | `RRF_OFFSET` = 3 -> 1 | **lost** | cost -0.002; kz offset 3 |
| 54 | 57717072 | 0.472 | 0.452 | -0.020 | `w_top` = 0.25 -> 0.35 | **lost** | cost -0.020; kz 0.25 |
| 55 | 57717077 | 0.472 | 0.472 | +0.000 | `w_top` = 0.25 -> 0.15 | **live0** | tied 0.472; kz 0.25 |
| 56 | 57717081 | 0.472 | 0.471 | -0.001 | `tail rescue` = 0 -> 3 | **lost** | cost -0.001; kz 0 |
| 57 | 57717084 | 0.472 | 0.466 | -0.006 | `RRF_OFFSET` = 3 -> 5 | **lost** | cost -0.006; kz offset 3 |
| 58 | 57791876 | 0.477 | 0.477 | +0.000 | `CUSTOM w_top` = 0.25 -> 0.15 | **live0** | tied 0.477; kz 0.25 |
| 59 | 57791879 | 0.477 | 0.473 | -0.004 | `CUSTOM w_mid` = 0.75 -> 0.875 | **lost** | cost -0.004; kz 0.75 |
| 60 | 57791883 | 0.477 | 0.471 | -0.006 | `CUSTOM rescue` = 0 -> 3 | **lost** | cost -0.006; kz 0 |
| 61 | 57791886 | 0.472 | 0.472 | +0.000 | `w_mid` = -> 0.75 | **baked** | w_mid 0.75 is kz's CUSTOM |
| 62 | 57023539 | 0.435 | 0.435 | +0.000 | `fragment-gap rescore FRAG_LAM` = off -> 0.5 | **retired** | old fusion FRAG_LAM; absent |
| 63 | 57063642 | 0.435 | 0.434 | -0.001 | `licence-filtered MassBank promotion` = off -> on | **retired** | old MassBank filter; absent |
| 64 | 57064051 | 0.435 | 0.432 | -0.003 | `tail union (Morgan-2 Tanimoto interleave, ranks 2-25)` = off -> on | **retired** | old tail union; absent |
| 65 | 57064564 | 0.435 | 0.435 | +0.000 | `extlib EXT_BONUS` = 0 -> 0.05 | **retired** | EXT_BONUS absent |
| 66 | 57096475 | 0.440 | 0.432 | -0.008 | `ALPHA` = 0.6 -> 0.85 | **retired** | old E006 ALPHA; absent |
| 67 | 57096476 | 0.440 | 0.405 | -0.035 | `PubChem join (+ POP_LAM 0.25 -> 0)` = off -> on | **retired** | old PubChem join; absent |
| 68 | 57099114 | 0.440 | 0.440 | +0.000 | `fusion shortlist window` = 40 -> 80 | **retired** | old fusion window; absent |
| 69 | 57133795 | 0.440 | 0.431 | -0.009 | `ALPHA` = 0.6 -> 0.4 | **retired** | old E006 ALPHA; absent |
| 70 | 57133797 | 0.440 | 0.440 | +0.000 | `library shield (rajrajak99 apex v290)` = off -> on | **baked** | kz's leader is always shielded (LIB_HIT_GATE 0.78, MASS_LIB_TAU 0.9) |
| 71 | 57143816 | 0.441 | 0.441 | +0.000 | `MetFrag-lite gap re-rank weight` = 0.5 -> 0.8 | **retired** | old MetFrag gap weight; absent |
| 72 | 57143819 | 0.441 | 0.440 | -0.001 | `fragment score also on ICEBERG-only molecules` = off -> on | **retired** | old fragment-on-ICEBERG rule; absent |
| 73 | 57181581 | 0.441 | 0.441 | +0.000 | `group fragment fallback (flexonafft)` = off -> on | **retired** | old group fallback; absent |
| 74 | 57218552 | 0.443 | 0.442 | -0.001 | `MODE` = rank2 -> rank2e1 | **retired** | old e2rank2 MODE; absent |
| 75 | 57256635 | 0.446 | 0.450 | +0.004 | `engine-2 GBM max_depth` = 6 -> 7 | **retired** | engine-2 GBM (+0.004 here, -0.006 on 3 other bases) |
| 76 | 57298854 | 0.451 | 0.451 | +0.000 | `engine-2 GBM max_depth` = 6 -> 7 | **retired** | engine-2 GBM; tied; absent |
| 77 | 57341650 | 0.451 | 0.444 | -0.007 | `FPNet A -> our retrain` = his -> ours | **retired** | FPNet retrain; absent |
| 78 | 57467438 | 0.462 | 0.456 | -0.006 | `engine-2 GBM max_depth` = 6 -> 7 | **retired** | engine-2 GBM (-0.006); absent |

Counts: **8 baked, 1 LIVE+, 12 live0, 20 lost,
2 dominated, 34 retired, 1 n/a** (78 total).
The 5 excluded `GL_LAM 1.0 -> 1.5` rows are the notebook's "Unclear" block (same description, five different
scores, 0.467/0.467/0.466/0.466/0.447); they are not counted as arms, and their best result ties the base.

### The five winners in the notebook's own words

| rank | ref | base | score | delta | arm | why it is not a 0.514 test |
|---|---|---|---|---|---|---|
| 1 | 58141942 | 0.478 | 0.484 | +0.006 | extlib overlay `TAU 0.85 -> 0.80` | kz's extlib cell already sets `TAU = 0.80` (cell 15, verified once) |
| 2 | 58757554 | 0.501 | 0.505 | +0.004 | APRIOR `_AP_KEEP1 True -> False` | **live**: kz still has `_AP_KEEP1 = True` |
| 3 | 58380172 | 0.488 | 0.492 | +0.004 | N-1c `LAM 0.25 -> 0.35` | kz `_NNET_LAM = 0.35` |
| 4 | 57682684 | 0.468 | 0.472 | +0.004 | consensus `w_top 0.25, w_mid 0.75` | kz `VARIANT='CUSTOM'` with exactly `0.25/0.75` |
| 5 | 57256635 | 0.446 | 0.450 | +0.004 | engine-2 `GBM max_depth 6 -> 7` | no engine-2 GBM in kz; the same change lost -0.006 on the other three bases |

The same `_AP_KEEP1` knob has two more rows: 58688693 (+0.001 on 0.498) and 58800522 (+0.000 on 0.506).
So its board record is **+0.004 / +0.001 / 0.000**, not a clean +0.004.

---

## 2. The one proposed test

All checks: `analysis/deepseek/arms_pairs.py`. `old` occurs **exactly once** in
`kaggle/p514-kz/casmi26-p514-kz.ipynb` (notebook cell 22 = code cell 19, the APRIOR config), and `new` occurs
0 times.

```
old:  _AP_KEEP1 = True        # True: rank 1 never changes (ranks 2-25 re-ordered only)
new:  _AP_KEEP1 = False       # False: rank 1 may change; _AP_PROTECT keeps library-backed leaders
```

**Why.** APRIOR is the only stage that scores the molecule's *observed adduct pattern* against each candidate's
structure (acid/base SMARTS, Morgan counts). With `KEEP1=True` it may only reorder ranks 2-25, so it can never fix
a rank-1 candidate that is a poor structural explanation of the molecule's `[M-H]-`/`[M+H]+` pattern. Flipping the
flag lets it try rank 1, while `_AP_PROTECT=True` and `_AP_PROTECT_LIB=0.90` keep every leader that has a strong
library match (and any leader the extlib overlay moved) pinned. This is the same protected variant that produced
the +0.004 board result on the 0.501 stack; the kz APRIOR cell is the same code, just with the flag still at the
default.

**Mechanism / how rare it is.** `ap_rerank` scores `-1.5*ln(rank) + 0.5*loglik`. Rank 2 overtakes rank 1 only if
`0.5*(ll2-ll1) > 1.5*ln(2) = 1.0397`, i.e. a log-likelihood gap **> 2.08** across the four observed adducts.
That is a strong structural disagreement (e.g. a leader with no acid site where the molecule shows an `[M-H]-`
spectrum), not a coin flip. Rank 3+ needs even more, so the arm is effectively a rank-2 -> rank-1 test.

**Risk.**
- The board delta is **one molecule**: the notebook's own calibration is ~0.004 per rank move, and +0.004 is
  exactly one rank-2 -> rank-1 fix. The 0.506 run tied, so 1 of 3 measurements is positive; a re-run can be 0.000.
- Two later stages can undo the move: NPX may swap rank 1 (`_NPX_RANK1=True`) and the final fusion cell re-decides
  rank 1 inside same-formula groups. If APRIOR promotes an isomer, the fusion's 0.5/0.5 z-vote can put the old
  leader back. That is a real reason the 0.514 base may score lower than the 0.501 base.
- The private board uses different spectra (the notebook's own warning). A rank-1 move that is right on this
  board can be wrong on the private one; the arm has no offline leak-free measurement here.

**Expected value.** Best case +0.004 (one molecule), tie more likely, and a small chance of -0.004. It is a
low-variance, one-slot test, not a way to reach 0.529.

---

## 3. Second and third slot: nothing clears the bar

The task allows up to three. Only P1 has a positive board delta. The closest unbaked knobs are below; each
`old` occurs exactly once and each `new` is absent (checked by `arms_pairs.py`), but each measured **0.000** on
its own base, so none is predicted to add +0.002:

| exact `old` | exact `new` | arm record |
|---|---|---|
| `'kmax': 1,` | `'kmax': 2,` | 59025864: 0.510 -> 0.510 (0.000), same 0.510 code |
| `'c1': 1.5,` | `'c1': 1.25,` | 59025867: 0.510 -> 0.510 (0.000), same 0.510 code |
| `TAU = 0.80` | `TAU = 0.75` | 58151856: 0.484 -> 0.484 (0.000) |
| `K_PEAKS = 4` | `K_PEAKS = 3` | 58151907: 0.484 -> 0.484 (0.000) |
| `LIB_TAU = 0.90` | `LIB_TAU = 0.95` | 58151919: 0.484 -> 0.484 (0.000) |
| `POP_W, SPEC_W, NP_W = 0.12, 0.12, 0.12` | `POP_W, SPEC_W, NP_W = 0.10, 0.10, 0.12` | 58141943: 0.478 -> 0.478 (0.000) |

If a third slot must be spent, the two VT margins are the least-bad (same 0.510 code as the 0.514 lineage), but
the notebook's lesson is "favour the arms that moved most, not the ones that tied" - they did not move.

Two more traps from the table, do not re-propose:

- **`VARIANT='V4'` was +0.002, but `CUSTOM 0.25/0.75` was +0.004 and is already in kz.** V4 is dominated.
- **`engine-2 GBM max_depth 7` was +0.004 on one base and -0.006 on three others** - inconsistent even where
  the engine exists, and the engine is gone in kz.

---

## 4. What the notebook says nobody ran (and why it is not a test here)

- **C7-C13**: seven campaign arms marked "not results: they need a full run on the visible molecules, and our
  commit-time run covers 12 real lists of 400". The notebook gives no change and no score for any of them; a
  proposal would be invented, not mined. (C7-C13 in `diff511_report.md` are different, unrelated cell edits.)
- **C46** `DUAL_MODE_MAX_PPM 3.0 -> 5.0`: never submitted; our 0-list-difference count covered only 12 real
  lists, so the notebook itself refuses to call it evidence.
- **The 0.512 parent-spectrum cell**: the notebook's closing observation - "the parent-spectrum evidence of the
  0.512 notebook is not in this pipeline; the two have not been combined on our account". Alone it was +0.001
  (0.511 -> 0.512, sub 59148816); it is a whole-cell merge with the fusion, not a one-line arm, and its
  spectral evidence may overlap the fusion's. Worth a separate job, not one of these three slots.

One more mismatch worth knowing: kz is not byte-identical to the 0.514 submission. The 0.514 (sub 59176352) ran
the unguarded exp355 cell, which hands the same ICE items to GLACIER (kz calls this `AS355`); kz hardens it to
`ICEGL_GL_POLICY='H1N1'` (real `[M+H]+` only). That is a separate cell setting with its own board arm
(H1N1 +0.008 on the older 0.467 lineage) and is already covered in `p514_diff.md`; it is not one of the 78 arms.

---

## 5. Files

| file | what it does |
|---|---|
| `analysis/deepseek/arms.md` | this report |
| `analysis/deepseek/arms_dump.py` | dumps all 33 cells + outputs of the 78-arms notebook to `work/arms_78_full.txt` |
| `analysis/deepseek/arms_parse.py`, `arms_list.py` | parse and count the arms table (78; 5 > +0.002, 9 rose, 27 tied, 42 fell) |
| `analysis/deepseek/arms_scan.py` | finds the knob values in kz's code cells |
| `analysis/deepseek/arms_pairs.py` | verifies every `old` occurs once and every `new` is absent in `kaggle/p514-kz` |
| `analysis/deepseek/work/arms_78_full.txt` | full cell+output dump of the notebook |

---

## Reply summary (10 lines)

1. The notebook is our own 210-submission history: 78 one-knob arms on 29 fixed bases, 0.435-0.511; all ran.
2. 5 gained >+0.002 (max +0.006), 9 rose, 27 tied, 42 fell; none ran on the 0.512/0.514 base.
3. 3 of the 5 winners are already baked into kz (TAU 0.80, N-1c LAM 0.35, CUSTOM 0.25/0.75).
4. The 4th winner (engine-2 GBM depth 7) edits an engine kz does not contain, and it lost on 3 other bases.
5. The 5th is live: `_AP_KEEP1 True -> False` (APRIOR may change rank 1, library-backed leaders protected).
6. Its record is +0.004 (0.501), +0.001 (0.498), 0.000 (0.506); +0.004 is one rank-2 -> rank-1 molecule.
7. It is the only arm that clears the +0.002 bar; the other 12 unbaked knobs each measured exactly 0.000.
8. Exact pair verified once in kz cell 22: `_AP_KEEP1 = True ...` -> `_AP_KEEP1 = False ...`.
9. Risk: NPX and the fusion can both undo a rank-1 move, and the private board is a different draw.
10. Nobody ran C7-C13 / C46 (no change or score recorded); the 0.512 parent-spectrum merge is a job, not an arm.
