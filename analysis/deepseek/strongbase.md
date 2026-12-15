# STRONGBASE — the bench rebuilt on a strong base, calibrated against the board

**Verdict: NO. A stronger base does not make this bench agree with the board.** It fixes the one board fact that is
structural (`top40` = tie) and it *worsens* the GL-weight fact: on the real pipeline's own pre-fusion list the GL
weight the deployed cell already uses (1.5) is worth **+0.094 MRR**, while the board says the cell is worth **+0.003**
in total (0.511 → 0.514). Every queued arm still passes the `lam_leak` gates, on a base that is still far weaker than
the board's, so passing them carries no information. The bench can be made to agree only by feeding it a list that is
already the cell's own output — where every arm is a tie by construction. Details, and what that leaves live, below.

---

## 1. The strong base exists, and it is real

`work/out_v66-sim{0..5}/rank_rows.parquet` — the real 0.51x pipeline code with `SIM_DETRAIN=1` (pool rows replaced
by non-train structures: "620 of hidden sids 641"), 693 molecules, 26,552 candidate rows.

- `fused_rank` = position in the fused list **before** the ICEBERG/GLACIER re-ordering (`kaggle/nb_src/v66/c18z.py`
  L1-3, L21-27). Verified: re-running `gl_fuse.rerank_multi` on that order with the deployed weights
  (ICE 1.0, GL 1.5) reproduces the submitted `final_rank` exactly for **636/690** molecules.
- Replaying the deployed cell on `fused_rank` gives **MRR 0.7336, top-1 0.5464** — the published SIM instrument is
  0.7294 / 0.543 (`budget.md` §1). So the replay is the pipeline, and `fused_rank` is the list the cell consumes.
- **Base strength: MRR@25 0.5504, top-1 25.4 %, ranks 2-5 72.8 %, 6-25 1.7 %, absent 0.1 %** — against the old
  popularity bench's 0.4017 / 28.7 %. This is the strongest leak-free base available offline.
- Leak status: `SIM_DETRAIN=1` means the truth *and* the rivals are outside the MSG train fold, so **the whole SIM is
  CLEAN by construction**. There is no separate `NOT_TRAIN` population here: the SIM's truths are the hidden set, which
  is in no MSG fold. `CLEAN`/`NOT_TRAIN` numbers in §5 come from the bench that has the fold labels.

## 2. The arms on the strong base (CLEAN, n = 690)

`kz` = `[0.5, 0.5]`, prior `1/(i+1)`, `top_n 25`, `min_covered 2` — the cell's own arithmetic, run on `fused_rank`.

| arm (one change) | MRR | Δ vs kz [95 % CI] | top-1 | fix:brk |
|---|---|---|---|---|
| base, no re-scoring | 0.5504 | — | 0.2536 | — |
| kz `[0.5,0.5]` (reference) | 0.5694 | — | 0.2551 | — |
| GL `0.5 → 0.85` (`[0.5,0.85]`) | 0.6023 | **+0.0329** [+0.0245,+0.0423] | 0.3043 | 34:0 |
| GL `0.5 → 1.0` (`[0.5,1.0]`) | 0.6223 | **+0.0529** [+0.0413,+0.0649] | 0.3435 | 62:1 |
| GL `0.5 → 0.65` (`[0.65,0.65]`) | 0.5852 | **+0.0158** [+0.0103,+0.0220] | 0.2768 | 15:0 |
| prior `1/(i+1) → 1/(i+2)` | 0.5880 | **+0.0186** [+0.0121,+0.0258] | 0.2899 | 24:0 |
| `top_n 25 → 40` (reach) | 0.5686 | −0.0008 [−0.0021,+0.0003] | 0.2551 | 0:0 |
| ICE `0.5 → 0.65` (`[0.65,0.5]`) | — | **not measurable**: the SIM ran `ICE_MAX_MOLS=0`; `ice` is non-null on 1.4 % of rows | | |
| NLC / NLC+`[0.5,0.85]` | — | **not measurable**: NLC needs spectra; the SIM spectra exist only inside the Kaggle run | | |
| deployed cell (fused_score + GL 1.5, whole list) | 0.7336 | +0.1642 [+0.1433,+0.1852] | 0.5464 | 217:16 |

The board's numbers, for comparison: the **entire** fusion cell is worth +0.003 (0.511 → 0.514); GL 1.5 → 0.65 is
−0.001; GL weight up has never paid (11-05 `GL_LAM 1.5` hurt); `top40` ties. So on the real cell input the bench
over-rewards the GL weight by **30-60×** and the prior by ~10×, and only `top40` agrees — because it is a tie in the
arithmetic (slot-preserving re-ordering cannot move a candidate past the `top_n` cut in the direction that helps).

## 3. Calibration against the three board facts

| board fact | old pop bench (clean) | **SIM pre-fusion (CLEAN)** | SIM post-fusion | pop+neural (clean) |
|---|---|---|---|---|
| `top40` = tie (±0.000) | no-op (25-list) | **−0.0008** ✔ | **0.0000** ✔ | no-op (25-list) |
| `[0.65,0.65]` = −0.001 | n/a | **+0.0158** ✘ | **−0.0010** ✔ | **+0.0099** ✘ |
| GL weight up loses | +0.0085 × | **+0.033 / +0.053 / +0.094** ✘ | **−0.004 / −0.004 / −0.009** ✔ | +0.012 / +0.013 ✘ |
| whole cell +0.003 | +0.0275 × | **+0.183** ✘ | — | — |

"SIM post-fusion" = run the arms on `final_rank`, the order the cell itself produced. It matches the board to
**±0.001 on all three facts** — but it is the cell applied to its own output, so its flatness is a fixed-point/ceiling
artefact, not an independent measurement. **It cannot measure the cell's value, only that a second pass is a no-op.**

## 4. Why: the bench's reorderable mass is 7× the board's

| population | rank-1 | mass in ranks 2-25 | MRR@25 | kz Δ | GL 0.85 Δ |
|---|---|---|---|---|---|
| hidden board (post-cell) | 0.440 | **0.041** | 0.481 | — | — |
| old pop bench (clean) | 0.287 | 0.115 | 0.402 | +0.0275 | +0.0085 |
| SIM pre-fusion (the cell's input) | 0.254 | **0.297** | 0.550 | +0.0190 | +0.0503 |
| SIM submitted order | 0.546 | 0.187 | 0.734 | −0.0037 | −0.0036 |

Mass-correcting the SIM pre-fusion delta by `0.041 / 0.297` takes GL 0.85 from +0.050 to **+0.007**; the board
measured −0.001. So the rank shape explains ~85 % of the over-reward; the remainder is the isomer signal simply not
transferring to the hidden/timsTOF set. **A stronger base shrinks the mass only if it also raises rank-1**, which is
what this ladder does — and where it lands:

| base | base MRR | base top-1 | mass 2-25 | GL 0.85 | GL 1.0 | GL 0.65 | prior `1/(i+2)` | `top_n 40` |
|---|---|---|---|---|---|---|---|---|
| λ0 0.35 | 0.5627 | 0.2536 | 0.3090 | +0.0475* | +0.0656* | +0.0190* | +0.0292* | −0.0029 |
| λ0 0.50 | 0.5686 | 0.2551 | 0.3135 | +0.0503* | +0.0698* | +0.0194* | +0.0316* | −0.0030 |
| λ0 0.85 | 0.5985 | 0.3000 | 0.2985 | +0.0275* | +0.0494* | +0.0039 | +0.0124* | +0.0015 |
| λ0 1.00 | 0.6147 | 0.3304 | 0.2842 | +0.0145* | +0.0312* | +0.0004 | +0.0069* | +0.0013 |
| λ0 1.50 | 0.6603 | **0.4174** | 0.2429 | −0.0009 | −0.0011 | −0.0003 | +0.0013 | +0.0015 |

`base(λ0)` = the pipeline's own list re-ordered by its own GL at weight λ0 (so λ0 sets the strength of the list the
cell receives); `*` = CI lower > 0. Every arm collapses to ≤0.0015 by **top-1 ≈ 0.42** — and the board's input must
already be at ≈0.44 rank-1, because the whole cell is worth only +0.003 there. **So the board's ties are predicted by
the trend, but only at a strength no leak-free offline base reaches from the outside.** This is the answer: the bench
disagrees because the base it can build (top-1 0.25) is 0.19 below the base the board actually feeds the cell.

## 5. The other instrument — the sanpier holdout model — fails at step 1

`work/isobench/bench.json` (1,475 molecules), scored with `ext/sanpier__casmi-spectrum-model-v1/best_validation_model.pt`
(`work/strongbase/neural.json`). Base = `1/(3+rank_pop) + w/(3+rank_nn)`, w = 0.25 on the v1 leader else 0.75 (cell 0
CUSTOM). All numbers CLEAN / NOT_TRAIN, `top_n 25`.

| | CLEAN n=394 | NOT_TRAIN n=541 |
|---|---|---|
| popularity prior | 0.4017 / top-1 0.2868 | 0.4706 / 0.3586 |
| **neural alone** | **0.3101** / 0.1827 | **0.3288** / 0.1941 |
| strong base (pop+neural) | **0.3905** | **0.4259** |
| kz on that base | 0.4154 | 0.4639 |
| `[0.5,0.85]` | +0.0120 [+0.0041] | +0.0193 [+0.0110] |
| `[0.5,1.0]` | +0.0132 [+0.0038] | +0.0210 [+0.0117] |
| `[0.65,0.5]` | +0.0037 [−0.0005] | +0.0079 [+0.0026] |
| `[0.65,0.65]` | +0.0099 [+0.0023] | +0.0168 [+0.0087] |
| prior `1/(i+2)` | +0.0062 [−0.0006] | +0.0139 [+0.0066] |
| `top_n 31` (reach, 31-list) | +0.0032 [−0.0004] | +0.0032 [+0.0000] |

The neural model is *worse than the popularity prior* (0.31 vs 0.40 clean), so pop+neural is **weaker** than the old
bench base (0.3905 < 0.4017) and every arm grows: `[0.5,0.85]` is +0.0120 here vs +0.0085 on pop. This is the ladder
in reverse and it is the second independent confirmation that **arm delta is a decreasing function of base strength**.
The fingerprint route cannot be used to build a strong base at all.

**NLC / NLC+`[0.5,0.85]`** — cached scores exist for only 150/1,387 molecules (95 CLEAN, 150 NOT_TRAIN); the rest have
`score=None`. On that fixed subset, same molecules, kz baseline 0.4162 (full-population bias +0.0007) / 0.4899
(+0.0260): `NLC→kz` **+0.0144** [+0.0038,+0.0279] (+1/−0) clean, **+0.0101** [+0.0004,+0.0223] (+2/−0) NOT_TRAIN;
`NLC→[0.5,0.85]` **+0.0277** [+0.0112,+0.0482] clean, **+0.0228** [+0.0093,+0.0383] NOT_TRAIN. That reproduces
`next10.md`'s +0.0137 on the same base — and that base is 0.42, i.e. the weak end of the ladder, which is why the
number is large.

## 6. Which queued tests still pass the `lam_leak` gates?

Gates as fixed in `lamleak_run2.py` (reused unchanged): (1) NOT_TRAIN CI lower > 0 **and** fix:break ≥ 2; (2) clean
CI lower ≥ −0.001 and ratio ≥ 2; (3) mechanism positive off-train.

| arm | gates on the labelled bench | SIM pre-fusion | SIM fixed point | read |
|---|---|---|---|---|
| `[0.5,0.85]` | **pass** (+0.0193 21:1 / +0.0120 10:1) | **+0.0329** | −0.0036 | sign flips with base strength → no estimate |
| `[0.5,1.0]` | **pass** (+0.0210 24:2 / +0.0132 12:2) | **+0.0529** | −0.0040 | same |
| `[0.65,0.5]` | **pass** (+0.0079 9:0 / +0.0037) | not testable (no ICE) | — | the only queued arm whose mechanism is orthogonal to GL; weakest verdict but also the least contradicted |
| `[0.65,0.65]` | **pass** (+0.0168 19:1 / +0.0099 9:1) | **+0.0158** | **−0.0010** | bench false positive: the board says −0.001, the fixed point says −0.0010 |
| prior `1/(i+2)` | **pass** (+0.0139 16:1 / +0.0062) | **+0.0186** | +0.0011 | order-independent-ish, but board-scale ≈ 0 |
| `top_n 40` | **fail** (CI lower = 0.0000) | −0.0008 | 0.0000 | structural tie, not a test |
| NLC | **pass** (+0.0101 2:0 / +0.0144 1:0, n=150/95) | not testable | — | already queued; expectation ≤ +0.004 |
| NLC+`[0.5,0.85]` | **pass** (+0.0228 4:0 / +0.0277 3:0) | not testable | — | same, and it inherits the GL sign problem |

So **seven of the nine still pass** — and that is the finding, not the reassurance: the gates have no base-strength
control, so at 25 % rank-1 every re-ordering clears them. The gates are a "worth a slot" filter (as `next10.md`
already says), not a board-value estimate. **The only board-scale evidence we have is the board itself, and it says
all of these are ties.**

## 7. What I would do with this

1. **Do not promote anything on a bench Δ.** The estimated board effect of the whole fusion cell is +0.003 ± 0.016;
   every arm here is smaller than the cell.
2. Keep `[0.65,0.5]` (ICE up) and `1/(i+2)` if slots are free: both are orthogonally motivated, neither is
   contradicted by the fixed-point rung, and both were already queued. Do **not** add `[0.65,0.65]` or `[0.5,1.0]`
   on bench evidence — the one board measurement of a GL-weight cut (0.513) and the fixed-point rung both say no.
3. `top_n 40` is a mathematical tie at 25-candidate lists; there is nothing to test. Its board result (0.514) is a
   confirmation that the lists were shorter than 40, not a measurement.
4. The next instrument that could actually decide anything is one whose base is **not** detrained: the board's own
   pre-fusion list. `a511`-vs-`p514` is that experiment and it already ran (+0.003). Any further offline work on
   fusion weights is re-measuring the same 0.041 of metric mass.

## 8. Not measurable here (explicit)

- **ICE weight** (`[0.65,0.5]`, the ICE half of `[0.65,0.65]`): the SIM config has `ICE_MAX_MOLS=0`, so `ice` is
  non-null on 372/26,552 rows and ICE arms are exact no-ops. There is no leak-free ICE-scored list offline.
- **NLC / NLC+`[0.5,0.85]` on the strong base**: NLC needs spectra; only 150 molecules have cached scores, and none
  of them are SIM molecules. The strong-base NLC test cannot be run without the Kaggle spectra.
- **Reach beyond the list**: the SIM's absent bucket is 0.14 % (detraining leaves the truth reachable), the board's is
  38.8-44 %. The SIM therefore cannot price any coverage/reach arm — ~40 % of the board metric is invisible to it.
- **timsTOF stratum: not available.** No instrument label in `rank_rows` or `bench.json`; the hidden set is 100 %
  timsTOF and `big_class3.md` records that GLACIER's isomer discrimination is least proven exactly there. Every GL
  number above is a proxy for a timsTOF-negative target.
- The `SIM post-fusion` rung is the cell applied to its own output: its ties are partly by construction, and it must
  not be read as "the cell is worthless".

## 9. Files

| file | what |
|---|---|
| `analysis/deepseek/sb_sim.py`, `sb_sim2.py`, `sb_sim3.py` | frame checks; `fused_rank` vs `final_rank`; replay 636/690 |
| `analysis/deepseek/sb_sim_arms.py` → `work/strongbase/sim_arms.txt` | §2 tables (pre- and post-fusion rungs, by src) |
| `analysis/deepseek/sb_sim_ladder.py` → `work/strongbase/ladder.txt` | §4 strength ladder |
| `analysis/deepseek/sb_score.py` → `work/strongbase/neural.json` | sanpier scoring of `work/isobench/bench.json` |
| `analysis/deepseek/sb_arms2.py` → `work/strongbase/arms.txt` | §5 pop+neural base, CLEAN/NOT_TRAIN, 25- and 31-lists |
| `analysis/deepseek/sb_nlc_arms.py` → `work/strongbase/nlc_arms.txt` | §5 NLC subset |
| `analysis/deepseek/sb_buckets.py` → `work/sb_buckets.txt` | old-bench bucket masses used in §4 |

Scripts run with `py -3.14 -X utf8`; nothing was pushed, submitted, or written outside `analysis/deepseek/`.

---

1. **Verdict: no.** A stronger base does not reconcile the bench with the board; it reproduces only `top40` = tie
   (structural) and inflates the GL-weight arm from +0.0085 to +0.050.
2. The strong base is real: the v66 SIM pre-fusion order, replayed cell = MRR 0.7336 / top-1 54.6 % (published
   0.7294 / 0.543), base 0.5504 / 25.4 % — versus the old popularity bench's 0.4017 / 28.7 %.
3. On that base GL 0.85 = **+0.0329**, GL 1.0 = **+0.0529**, `[0.65,0.65]` = **+0.0158**, prior `1/(i+2)` =
   **+0.0186**, `top40` = −0.0008. Board: +0.003 for the whole cell, −0.001 for the GL cut, tie for `top40`.
4. The bench matches the board (±0.001 on all three facts) only on the submitted order — i.e. the cell applied to its
   own output, where a second pass is a no-op. That agreement is real but vacuous.
5. Cause, measured: reorderable mass (MRR in ranks 2-25) is 0.041 on the board, 0.115 on the old bench, **0.297** on
   the SIM pre-fusion list. Every arm collapses to ≤0.0015 once the base reaches top-1 0.42 — which is where the
   board's input must sit.
6. The sanpier holdout model is **worse than the prior** (0.3101 vs 0.4017 clean), so the pop+neural base is weaker
   than the old bench (0.3905) and its arm deltas grow: `[0.5,0.85]` +0.0120 clean / +0.0193 NOT_TRAIN.
7. NLC, on the 95 CLEAN / 150 NOT_TRAIN molecules that have scores: +0.0144 / +0.0101; NLC+`[0.5,0.85]` +0.0277 /
   +0.0228 — the same numbers as before, on a base at 0.42, i.e. the weak end of the ladder.
8. Gates: **seven of nine queued arms still pass** (`top40` and one reach variant fail marginally). The gates are not
   base-strength-controlled, so that is not evidence of board value.
9. Read every number above as `CLEAN` (SIM: entire population detrained; bench: truth absent from MSG everywhere) or
   `NOT_TRAIN` (truth absent from the MSG train fold). ICE weight and strong-base NLC are **not measurable offline**;
   the timsTOF stratum is absent from both instruments.
10. Actionable: ship nothing on a bench Δ; keep `[0.65,0.5]` and `1/(i+2)` only as free-slot lottery tickets; drop
    `[0.65,0.65]`/`[0.5,1.0]` on GL evidence; `top40` is a mathematical tie. The board's 0.511-0.514 flatness over
    205 arms is the better estimator, and it says these are ties.
