# AN_LOSS — neutral losses as substructure gates

**Verdict: NO-GO.** Calibrated on train, the sheet's ten losses collapse to three usable gates
(CO₂, CH₃·, NH₃); the gate fires on 4 of the 100 bench molecules, three of the four fires are
spurious, and the MRR@25 delta over the shipped analog arm is **+0.0031 [95 % paired −0.0039,
+0.0150]** — not distinguishable from zero. The slot-side variant is **−0.0025 [−0.0075, 0.0000]**.
Even with a *perfect* detector the deployable rule only reaches **+0.0050 [0.0000, +0.0150]**, and a
looser calibration floor lands in the same place (**+0.0050 [0.0000, +0.0150]**, one fire). The
mechanism's bench ceiling is 2.5 % of the analog channel it would decorate (ship vs base = +0.199
mrr25). Two structural facts, both measured, are the cause: **on this project's timsTOF train the
glycoside losses are not rare-but-precise, they are absent** (only 0.6 % of train glycosides show any
162.0528 ± 10 ppm peak at zero floor; the matches are 99 % on non-glycosides; glucuronide has 1
training molecule, malonyl 0), and **the bench contains no truths to price them** (0/100 truths carry
an O-glycosidic pyranose; 2/100 any pyranose ring). No notebook change is justified.

---

## 1. The mechanism, exactly

Per molecule: detect the sheet's losses in its MS/MS (loss = effective precursor ion m/z − fragment
m/z, ±10 ppm on the loss mass, intensity above a per-loss floor fitted on train), map each loss to a
SMARTS (sugar rings for 162/146/132/176, malonate ester for 86, carboxylic acid for 44, methyl ether
for methoxy, heteroatom/aryl-methyl for 15, hydroxyl for 18, amine NH₂ for 17), and demote — stably,
never touching output rank 1 — every candidate in the deployed 25-list whose structure lacks the
substructure of a fired loss. Two application points were measured: the deployed list after the analog
merge (ranks 1–25) and the analog-order candidate list before the 5-slot choice (which tier rows enter
slots 2,4,6,8,10). Adduct shifts: 0 for `[M+H]+/[M−H]−/[M+Na]+/[M+Cl]−`, −(neutral mass) for the three
dimer adducts, +17.02655 for `[M+NH4]+`, +46.00548 for `[M+CH2O2−H]−`.

## 2. Design choices (default first, then the move)

1. **Detection default:** the NLC cell's rule — ≥ 2 % of base peak, loss ≥ 75 Da, 4 mDa / 8 ppm
   (`nlc.md` §1.4). Move: the sheet itself kills the default — five of its ten losses (15.02, 17.03,
   18.01, 31.99, 43.99) are below 75 Da, so inheriting the cutoff deletes half the mechanism by fiat,
   and NLC's 2 % was tuned on mixed-instrument library compounds, not the timsTOF queries this bench
   scores. So: per-loss floor fitted on this project's timsTOF train (183,091 molecules, bench keys
   excluded), tolerance ±10 ppm as the task fixes.
2. **Rerank default:** MetFrag-style soft scoring (add a loss-consistency term per candidate). Move:
   the deployed list is a rank list from a frozen pipeline; the only post-hoc mechanism a cell can
   execute is rank surgery, and the task says *demote*. Stable demotion, rank 1 untouched — the
   shipped analog cell also never touches rank 1 (slots 2,4,6,8,10), and `an_var.md` §2c measured
   rank 1 as the lock1 slot, the most expensive position in the submission.
3. **Loss admission default:** all ten losses enter the gate. Move: a loss enters only if the train
   fit reaches precision ≥ 0.90 with ≥ 30 fires — a hard-chemistry gate drops a loss that does not
   imply its substructure, it does not down-weight it.
4. **The 31.9898 "methoxy" mass:** 31.98983 is O₂ (2 × 15.994915), not CH₃O· (31.01839). Both masses
   were tested against the methoxy SMARTS on train; the fit rejected both (the sheet's mass fires 271
   times at floor 0 with precision 0.68 and never reaches 30 fires above it; the true mass fires 11
   times at precision 1.0 on the whole train).
5. **Reverse arm default:** symmetric absence-gating (loss absent → demote substructure-havers).
   Move: on timsTOF (median 93 peaks/spectrum) absence is CE and transmission, not chemistry; the
   reverse arm was enabled per loss only if P(has SMARTS | loss not fired) ≤ 0.05 at its floor —
   **no loss passed** (CO₂ 0.077, methyl 0.574, NH₃ 0.068), so the reverse direction was never
   benched.

## 3. What the bench can and cannot price (measured before any gating)

The bench is the `big_depth` 100 held-out timsTOF class-3 truths; truth structures from sanpier
`molecules.parquet` (100/100).

| loss → SMARTS | bench truths (n=100) | train timsTOF molecules (n=183,091) |
|---|---:|---:|
| hexose 162.0528 → glycosidic pyranose | **0** | 1,869 (1.0 %) |
| deoxyhexose 146.0579 → same | **0** | 1,869 |
| pentose 132.0423 → glycosidic furanose | 5 | 5,677 (3.1 %) |
| glucuronide 176.0321 → pyranose + ring COOH | **0** | **1** |
| malonyl 86.0004 → malonate ester | **0** | **0** |
| CO₂ 43.9898 → carboxylic acid | 2 | 19,887 (10.9 %) |
| methoxy → methyl ether/ester | 6 | 29,385 (16.1 %) |
| methyl 15.0235 → heteroatom-/aryl-CH₃ | 49 | 104,685 (57.2 %) |
| H₂O 18.0106 → hydroxyl | 96 | 40,846 (22.3 %) |
| NH₃ 17.0265 → amine NH₂ | 2 | 13,641 (7.5 %) |

Pattern-strictness robustness: with the loosest sugar ring (`[CX4]1[OX2][CX4][CX4][CX4][CX4]1`, no
glycosidic bond required) the bench count rises only to 2/100 and no bench truth has an O-bridged
pyranose; the train sample runs 0.9 % strict / 4.6 % loose-ring (10 k-molecule check). The bench
population simply does not contain the sheet's chemistry.

Raw loss matches on the 655 bench spectra (±10 ppm, *any* intensity): hexose 2 molecules, glucuronide
3, malonyl 2, pentose 1 — all at 0.001–0.011 relative intensity and all on molecules whose truth lacks
the substructure (agreement 0/2, 0/3, 0/2, 0/1): the expected chance background, not chemistry. The
losses that fire on real structures: H₂O 8 (7/8 truths have OH), CO₂ 5 (1/5), NH₃ 1 (0/1); methyl and
methoxy: **0/655 spectra**.

## 4. Train fit — which losses survive calibration

Fit on all 183,091 timsTOF train molecules (1,154,314 spectra; exactly the 100 bench keys excluded:
183,191 − 100 = 183,091, verified by the count). `mrl` =
max relative intensity of a peak at (precursor − shift − loss mass) within 10 ppm over the molecule's
spectra; floor = max recall subject to precision ≥ 0.90 and ≥ 30 fires. Full curves:
`work/an_loss_trainfit.json`.

| loss | fires @ floor 0 | precision ceiling (floor 0.5) | chosen floor | precision | recall |
|---|---:|---:|---:|---:|---:|
| hexose162 | 8,716 | 0.092 | — none — | | |
| deoxy146 | 7,879 | 0.041 | — none — | | |
| pentose132 | 5,168 | 0.154 | — none — | | |
| glucA176 | 6,189 | 0.032 | — none — | | |
| malonyl86 | 1,699 | 0.000 | — none — | | |
| co2_44 | 8,371 | 0.974 | **0.005** | 0.918 | 0.314 |
| meo31task (31.9898) | 271 | 1.000 (1 fire) | — none — | | |
| meo31 (31.0184) | 877 | 1.000 (11 fires) | — none — | | |
| me15 | 1,460 | 0.951 | **0.05** | 0.904 | 0.0024 |
| h2o18 | 20,613 | 0.795 | — none — | | |
| nh3_17 | 6,277 | 0.956 | **0.2** | 0.913 | 0.093 |

Reading: even at a zero intensity floor only 113 of 1,869 train glycosides show *any* 162.0528 ± 10 ppm
peak (recall 0.6 %), and 98.7 % of the molecules where the loss does fire have no sugar ring
(precision 0.013). H₂O fires often but never reaches 0.90 at any floor (0.795 at the strictest) — the
18.0106 ± 0.18 mDa window is dominated by non-water losses. NH₃ and CO₂ behave like the textbook; the
methyl radical passes only formally (recall 0.24 %). The reverse gate failed for every loss (§2.5).
The calibrated gate is **CO₂ @ 0.005, CH₃· @ 0.05, NH₃ @ 0.2**.

## 5. Bench result — paired against the shipped analog cell

Same arithmetic as `an_var.md`: base = frozen v66 model top-25 in the ±10 ppm window; `ship` = the
shipped last cell (cos⁴ anchors, 5 new keys at ranks 2,4,6,8,10). Baseline reproduced exactly:
ship warm mrr5 **0.10667** = `an_var.md`'s 0.10667. Neighbor lists: warm
`analog_var_neighbors_2ad.parquet`, cold / colder the `an_cold.md` lists. All deltas are paired
bootstraps vs `ship` on the same 100 molecules (4,000 draws, seed 7). Note: `an_cold.md`'s own arm
numbers use `analog.md`'s fused-rank arithmetic (§4 there); the numbers below use the exact merge
convention throughout, which is why the cold level (0.043) is not comparable to an_cold's 0.097 — the
lists and scenarios are identical, the arithmetic is the stricter one.

| arm | warm MRR@25 (Δ vs ship, 95 % CI) | cold Δ | colder Δ |
|---|---|---|---|
| ship (baseline) | 0.22899 | — | — |
| base (no analog) | 0.03016 | — | — |
| **g1 demote deployed 25** | **0.23204 (+0.0031 [−0.0039, +0.0150])** | +0.0050 [0.0000, +0.0150] | +0.0050 [0.0000, +0.0150] |
| g2 demote analog order (slots) | 0.22649 (−0.0025 [−0.0075, 0.0000]) | +0.0000 | +0.0000 |
| g1+g2 | 0.23149 (+0.0025 [−0.0050, +0.0150]) | +0.0050 | +0.0050 |
| g1 on pure base (diagnostic) | 0.03016 (−0.1988) | −0.0627 | −0.0231 |
| perfect-detection forward rule | 0.23399 (+0.0050 [0.0000, +0.0150]) | +0.0050 | +0.0050 |
| full-sheet oracle (uses truth, not deployable) | 0.25000 (+0.0210 [+0.0050, +0.0412]) | +0.0061 | +0.0050 |

In the `mrr5` convention (`1/(2r)`, `an_var.md`): g1 warm +0.00125 [−0.0025, +0.0075] →
**+0.0004** expected board points at 0.4 · 796/897 — two orders below the +0.015 bar.

Where the delta comes from (warm, all four firing molecules):

| molecule | fired | mrl | truth has SMARTS? | g1 effect |
|---|---|---|---|---|
| `RFROIEODOKKJMJ` | CO₂ | 1.000 (base-peak loss) | yes (COOH) | 24/25 demoted, truth 2 → **1** (+0.500) |
| `HUQUUNGPBAKTII` | CO₂ | 0.048 | **no** (spurious) | truth demoted 4 → 18 (−0.194) |
| `KQEVIRDFQKXDCH` | NH₃ | 0.228 | no (spurious) | truth absent from list (0) |
| `VCFKJIKMBFMOPW` | CO₂ | 0.043 | no (spurious) | truth absent from list (0); 464 analog-order rows demoted, 3 slot sets changed, net −0.0025 |

The entire measured point estimate is one molecule in which the CO₂ loss is the base peak. Three of
four fires are spurious — consistent with the 0.918 train precision (n = 4 is too small to
distinguish 3/4 from 1/4, but the direction matches). With perfect detection the spurious fires
disappear and the rule's ceiling is +0.0050: **the detector is not the binding constraint — the
mechanism's deployable headroom on this bench is small even in the ideal case.** The full-sheet
oracle's +0.0210 requires demoting candidates by the *truth's* two-sided profile, which no deployable
rule can know.

Sensitivity (looser bar): admitting H₂O at precision 0.795 (floor 0.5) and tightening CO₂/NH₃ to
their 0.95 floors leaves **one** firing molecule (`RFROIEODOKKJMJ`; the H₂O matches all sit at
≤ 0.151 intensity, below 0.5) and gives g1 **+0.0050 [0.0000, +0.0150]**, g2 **0.0000** — same
verdict from either direction.

## 6. What this establishes, and what it does not

- **Establishes:** on this project's timsTOF train (183 k molecules, bench keys excluded) the sheet's
  glycoside/glucuronide/malonyl losses carry no usable signal at ±10 ppm — precision ceilings
  0.03–0.15 — and H₂O never reaches 0.90; the only calibratable losses are CO₂/NH₃/CH₃·, and the gate
  they power moves MRR@25 by +0.003 [−0.004, +0.015] over the shipped analog arm (4 fires/100). The
  slot-selection variant does not help (−0.0025 warm). The reverse direction is unfittable for every
  loss. The bench contains no glycoside truths, so no configuration of the sheet's headline mechanism
  is testable here — and the train measurement shows it would not calibrate on timsTOF data anyway.
- **Does not establish:** that neutral-loss gating is dead as an idea on instruments whose MS/MS
  exhibits these losses (the classic Orbitrap/ion-trap glycoside literature the sheet quotes). It
  establishes that *this project's deployed instrument* does not produce them at ±10 ppm in its own
  training data, which is what the notebook would have to learn from. A bench with natural-product
  glycoside truths, or an MS/MS regime where 162.0528 actually appears (train recall 0.6 % at floor
  0 is the blocking number), would reopen it.
- The cold/colder arms reproduce an_cold.md's scenario conclusion (the analog channel degrades
  ~2.5× cold, 4× colder, here mrr25 0.229 → 0.093 → 0.053) and the gate's cold deltas (+0.005,
  CI touching 0 on 4 fires) are not more shippable warm than cold.

## 7. Deployment

None. The measured gate is not shipped. `an_loss_gate.py` next to this report is the validated
draft of the drop-in cell (fail-closed commit identical in shape to the shipped analog cell; reads
only `submission.csv` + `test.parquet`; floors/SMARTS as constants; its floor table holds exactly
the three losses the fit admitted — the sheet's headline losses are absent because the fit rejected
them) — kept for the artifact trail, not for shipping, per this verdict.

## 8. Reproduce

```
py -3.14 -X utf8 analysis/deepseek/an_loss_trainfit.py          # fit, ~23 min, 1 core
py -3.14 -X utf8 analysis/deepseek/an_loss_bench.py --workers 6 # main bench, ~5 min
py -3.14 -X utf8 analysis/deepseek/an_loss_fitloose.py          # sensitivity fit variant
py -3.14 -X utf8 analysis/deepseek/an_loss_bench.py --workers 6 --fit an_loss_trainfit_loose.json --out an_loss_bench_loose.json
```

Artifacts: `work/an_loss_trainmols.parquet` (183,091 × has/mrl), `work/an_loss_trainfit.json`,
`work/an_loss_trainfit_loose.json`, `work/an_loss_bench.json`, `work/an_loss_bench_loose.json`,
`work/an_loss_{trainfit,bench_run3,bench_loose}.txt` (logs), `an_loss_benchscan.py` (bench anatomy),
`an_loss_sugarchk.py` (pattern robustness), `an_loss_selftest.py` (merge/demotion arithmetic,
2,000-trial equivalence with the variants harness). No files outside `analysis/deepseek/` were
written; no Kaggle, web, git push, or submission.
