# BUDGET — where the missing points are

Read: `TASK_BUDGET.md`, `HANDOFF.md` (1170 recall study, 1188 negmode, 1217 fptwins, 1237 siteloc,
1266-1271 rank probes, 1274-1358 reranker/graft, 1498/2442 board arithmetic, 2243-2256 wide pool,
2439-2468 the 12-01 helper round), `analysis/deepseek/{big_depth,big_presence,big_identity,big_posiso,big_isomer,topn,next10,arms}.md`,
and the v66 SIM shards (`work/out_v66-sim0..5`).

## Verdict

1. **The board is 1/rank arithmetic, so one "MRR point" is one board point.** P1 (top-1 only) = 0.440,
   P5 = 0.477, full 25 = 0.481 (`HANDOFF.md:1266-1268`). The probes differ by exactly the MRR mass at
   each depth. The public LB has ~125 scored molecules, SE **0.016**, and deltas < 0.008 are ties on the
   private 400 (`HANDOFF.md:1197-1199`, `1498`).
2. **Bucket shares of the shipped 0.511 pipeline (hidden):** rank 1 = 44.0 %, ranks 2-5 = 8.5 %,
   ranks 6-25 = 3.3 %, **absent = 38.8-44 %**. Metric mass: 0.440 / 0.037 / 0.004 / 0.
3. **Max gain if a bucket were fixed:** absent **+0.388** (floor; +0.44 with the 0.60-recall anchor),
   ranks 2-5 **+0.048**, ranks 6-25 **+0.029 to rank 1 / +0.007 if only pulled into the top 3**,
   ranks > 25 **≈ 0**. Two buckets clear +0.015 on paper: absent and 2-5.
4. **The absent bucket is not a catalogue problem.** The truths are in the shipped 710 k pool —
   `big_identity` found **894/894** of the timsTOF "class-3" truths there with an identical SMILES string
   and 0.000 ppm mass error; the pool-absence was an InChIKey raw-vs-canonical bug. In the PubChem tier
   they sit at median popularity rank **2,690** in the ±10 ppm window, and the channel inserts only 5
   PubChem candidates (`big_presence`, `big_depth`). So bucket (a) is "in our pool, not in our 25 slots".
5. **NO-GO on a NEW method worth +0.015.** Every mechanism aimed at (a) measured ≤ +0.008 on the board
   (deep PubChem +0.005, positional-isomer expansion +0.003..0.006, FRIGID +0.002, MIST 0 fires/372,
   graft/derive negative). The only reproducible ≥ +0.015 offline gains in the whole budget sit in the
   ranks 2-25 channel and come from mechanisms that are already built (window 25→40 + λ: +0.017 offline;
   whole-order reranker: +0.026 through the deployed chain) — and their board expectation is
   **+0.004..+0.008**. The remaining spend with a measured sign is VT2 (+0.004..+0.008) and
   parent-spectrum rescoring (+0.001 measured, ref 59148816).

---

## 1. Instrument and its known bias

`v66 SIM` (6 disjoint shards, `SIM_DETRAIN=1`, leak-free): 694 molecules, 26,552 candidate rows, the real
0.51x pipeline code. Consolidated to `analysis/deepseek/work/budget/sim_buckets.parquet`
(`budget_sim.py` → `budget_buckets.py` → `budget_class.py`).

| quantity | SIM (n = 694) | hidden (probes, 400) |
|---|---|---|
| rank 1 | 377 = **54.3 %** | **44.0 %** |
| ranks 2-5 | 289 = **41.6 %** | **8.5 %** |
| ranks 6-25 | 24 = **3.5 %** | **3.3 %** |
| absent | 4 = **0.6 %** | **38.8-44 %** |
| MRR@25 | 0.7294 | 0.481 |
| recall@25 | 99.4 % | 55.8-60 % |

The SIM has the right pipeline and rival pool but **cannot produce absent truths** (detraining leaves
them in the candidate pool), so its 0.6 % absence is an artefact. It is used only for (i) the rank shape
inside 2-5 and 6-25 and (ii) which strata make rank worse. Hidden shares are the probes.

Rank histogram inside the SIM: 0→4, 1→377, 2→195, 3→67, 4→22, 5→5, 6→9, 7→4, 8→1, 11→2, 12→3, 14→1,
17→1, 20→1, 21→1, 25→1. Mean 1/rank in 2-5 = **0.437**; in 6-25 = **0.121**.

Hidden reconstruction: share(2-5) = 0.037/0.437 = **8.46 %**; share(6-25) = 0.004/0.121 = **3.31 %**;
absent = 1 − 0.440 − 0.0846 − 0.0331 = 0.442, or 0.388 with the 0.60 shuffle-recall anchor. I quote
**0.388** so the absent numbers are a floor. `big_posiso` independently uses a hidden class-3 share of
**0.42**.

## 2. The four buckets

| bucket | share | MRR mass | max gain → rank 1 | max gain → top 3 | closed attempts (measured) |
|---|---|---|---|---|---|
| (a) **absent / not in the 25** | 38.8 % | 0 | **+0.388** | **+0.129** | deep PubChem spectrum pick **+0.0048** through the 5 slots (`big_depth`, NO-GO); positional-isomer expansion **+0.003..+0.006** off a +0.019..+0.034 single-move oracle (`big_posiso`, NO-GO); wide 55.9 M pool truth top1 0.200 vs 0.549 (2243-2256); 67 M Tay library 0.5 %/2.4 % presence (1394); FRIGID top1 8.3 % ≈ +0.002 (1384-1392); MIST rank-1 0/372 fires (2439-2440); graft/derive **LB 0.478 / 0.482 negative** (1356-1358); probe26 = **0.000** (1288-1291) |
| (b) **rank 2-5** | 8.46 % | 0.037 | **+0.048** | — | whole-order reranker: hbglacier offline +0.077, rail **+0.003** (1274-1279); rr8full **+0.026 through the deployed chain** (2299-2311); rrk built, never scored (1281-1294); isomer physics best **+0.0046**, overrides all lose (`big_isomer`); siteloc **+0.0001** (1237-1240); fptwins realistic **+0.001** (1217-1220); N-1c +0.0004 (1367-1373); cespread +0.007 OOS (1630-1632) |
| (c) **rank 6-25** | 3.31 % | 0.004 | +0.029 | **+0.007** | probe26 = 0.000; "slots 6-25 almost worthless (0.004)" (1270-1271); tail/slot changes ≤0.003 (1170); **but** the 26-40 engine headroom is not empty: window 25→40 + λ gives **+0.017 off-line** (15:7 fix:break) with 93 truths entering the top 25 (`topn`) |
| (d) **> 25** | ~0 | 0 | 0 | 0 | probe26 = 0.000: nothing at 26-50 of the produced list; new candidates there cost ≤0.004 |

Arithmetic: `gain = share × (1 − mean 1/rank)`. b: 0.0846 × (1 − 0.437) = **0.0476**; c → rank 1:
0.0331 × (1 − 0.121) = **0.0291**; c → top 3: 0.0331 × (1/3 − 0.121) = **0.0070**; absent → rank 1:
0.388; absent → top 3: 0.129. `big_isomer` puts the whole ranks 2-25 channel at **+0.037 of the 0.511
score**, with a perfect discriminator worth +0.02..+0.04 — the same range.

**What a new absent-method is worth per point of recall** (floor anchor 0.388):

| recovers, at rank ≤ | +MRR |
|---|---|
| 5 % at rank 1 | **+0.019** |
| 10 % at rank ≤ 3 | +0.013 |
| 15 % at rank ≤ 3 | **+0.019** |
| 20 % at rank ≤ 5 | +0.016 |
| 40 % at rank ≤ 5 | +0.031 |

So (a) clears +0.015 only with **≥ 15 % of the missing truths in the top 3** (or ≥ 5 % at rank 1), with
zero false-insertion cost. Graft/derive failed exactly on the second condition.

## 3. Slices

SIM-conditional rows (n = 694). `oracle/mol` = average MRR gain per molecule of that stratum if its
truth were rank 1; multiply by the hidden share for a hidden ceiling.

### Ion mode (truth's own train rows; `neg_only` = no positive-adduct row anywhere)

| stratum | n | share | MRR | rank 1 | 2-5 | 6-25 | oracle/mol |
|---|---|---|---|---|---|---|---|
| pos_only | 232 | 33.4 % | 0.747 | 57.3 % | 37.9 % | 3.9 % | 0.253 |
| **neg_only** | 33 | 4.8 % (hidden ~7 %) | **0.604** | **33.3 %** | **57.6 %** | 9.1 % | **0.396** |
| both polarities | 429 | 61.8 % | 0.729 | 54.3 % | 42.4 % | 2.8 % | 0.271 |

Negative-only is genuinely worse (57.6 % of its truths sit at 2-5 vs 37.9 % for positive), but the
stratum is small: at 7 % hidden share the whole ceiling is 0.07 × 0.396 = **+0.028**. The mechanism
(neg MetFrag-lite/LGBM, `HANDOFF.md:1188-1191`) is +0.05..0.07 MRR *within* the stratum, fires on only
29/400 visible molecules and was estimated at **+0.004 LB**. Never LB-tested.

### Class

Class from the SIM's `cls1` flag (library hit) + COCONUT key membership + pool membership. The pool is
248,440 documented / 436,515 PubChem / 25,746 NP rows.

| class | n | share | MRR | rank 1 | 2-5 | 6-25 | oracle/mol |
|---|---|---|---|---|---|---|---|
| 1: in library (own spectra) | 89 | 12.8 % (hidden ~15 %) | **0.918** | 85.4 % | 14.6 % | 0 % | 0.082 |
| 2: COCONUT, no library hit | 279 | 40.2 % | **0.632** | **39.8 %** | **53.4 %** | 5.7 % | 0.329 |
| 2: PubChem/documented only | 318 | 45.8 % | 0.764 | 58.5 % | 39.0 % | 2.5 % | 0.217 |
| 3: hidden never-described | — | ~40-42 % | — | — | — | — | not measurable offline |

**Class 1 is solved** (0.918, 85 % at rank 1) and must be protected, not optimised — every LIB-gate arm
only cost points (0.511 library patch −0.007, `HANDOFF.md:2464`). **Class 2 without a library hit is the
loss centre**: 53 % of COCONUT truths sit at 2-5, twice the pipeline average. Class 3 cannot be built
offline: the sanpier split is 27,382/27,383 covered by the pool, and the 4,243-row "public-train
structures absent from the pool" population was **4,241/4,243 a key-convention artefact**
(`big_identity`, `big_presence`). Its real size is **2 molecules**.

Reweighting check: hidden class mix 15 / 21 / 24 / 40 with these conditional profiles gives
0.15·0.918 + 0.21·0.632 + 0.24·0.764 = **0.454**, within 0.03 of the 0.481 board. The class story and the
probe story are the same story.

### Same-mass window size (same formula, ±10 ppm, in the 710 k pool)

| window | n | share | MRR | 2-5 | oracle/mol |
|---|---|---|---|---|---|
| 1-20 | 209 | 30.1 % | 0.747 | 40.7 % | 0.253 |
| 21-60 | 177 | 25.5 % | 0.725 | 44.6 % | 0.275 |
| 61-150 | 183 | 26.4 % | 0.723 | 43.7 % | 0.277 |
| > 150 | 121 | 17.4 % | 0.740 | 37.2 % | 0.260 |

**Window size is not a lever.** MRR is flat (0.723-0.747), the 2-5 share is flat (37-45 %), the oracle
per molecule is flat (0.25-0.28). This contradicts the standing "44 % of windows are >60 structures, so
big windows are where the points are" (`HANDOFF.md:1170`): big windows are not where the pipeline loses
*relative to its own average*. The big-window lever was tested as siteloc (+0.0001) and fptwins
(+0.001), both closed.

### Sample source (SIM sampler — not a hidden stratum)

| src | n | MRR | 2-5 | oracle/mol |
|---|---|---|---|---|
| e180 (timsTOF) | 350 | 0.794 | 35.4 % | 0.206 |
| np (NP examples) | 234 | 0.674 | **52.1 %** | 0.326 |
| lib (library val) | 110 | 0.643 | 39.1 % | 0.358 |

NP and library-val molecules are the hard ones; timsTOF is easy. A sampling property, not targetable.

## 4. Why the "absent" bucket is not a catalogue problem

- `big_identity`: every one of the 894 timsTOF "class-3" truths has a pool row with the **identical
  SMILES**, identical formula and 0.000 ppm mass difference; only the InChIKey-14 convention differs
  (raw vs tautomer-canonical). 894/894 hit under the canonical key; 4,241/4,243 of the whole class-3
  population was the same artefact. **2 molecules** are genuinely absent.
- `big_presence`: specialty stores hold **3 of 897** class-3 truths; the PubChem tier holds them but at
  median popularity rank **2,690** in the ±10 ppm window (only 2 % in the top 60).
- `big_depth`: ranking that tier by a held-out spectrum scorer lifts truth into the top 60 six times
  more often than popularity (24 % vs 4 %), MRR@60 0.0324 — but the frozen merge inserts only **5**
  PubChem candidates, so the deliverable run gives **+0.0048** (optimistic); the truthful headline is
  +0.0115, below +0.015.
- `probe26` = 0.000: nothing sits at ranks 26-50 of the produced list, so the missing truths are not
  "just below the cut" either.

Read together: **the ~40 % absent bucket is "in our pool, outside our 25 slots"**, and the exclusion
happens in the frozen candidate cut (5,000 by partial spectrum + 200 by popularity, then 5 inserted).
Widening the catalogue (67 M library, extlib, 55.9 M pool) therefore never moved it, and deeper ranking
never sees it. `big_depth` is the only instrument that addresses the real failure, and its ceiling is
**+0.005**.

## 5. Ceiling vs evidence, per closed idea

| closed idea | bucket | measured | why it failed |
|---|---|---|---|
| wide 55.9 M pool | a | truth top1 0.200 vs 0.549 incumbent | worse model on a bigger window |
| 67 M Tay library | a | 0.5 %/2.4 % of pool-absent truths | wrong distribution; 30× window growth |
| FRIGID de novo | a | top1 8.3 %, ≈+0.002 | fingerprint prediction is the bottleneck |
| MIST rank-1-only | a, b | offline +0.034..0.043, **0/372 fires** | the lever never fires |
| graft / derive | a, b | LB 0.478 / 0.482 | precision collapses with novelty (4.4 % right when parents ≥0.55 are removed) |
| deep PubChem (`big_depth`) | a | +0.0048 through the slots | 5-slot channel, truth at rank 20-60 |
| positional isomers (`big_posiso`) | a | +0.003..+0.006 (oracle +0.019..+0.034) | only 20.8 % of truths are positional siblings; scorer puts the right one at rank 1 17.6 % |
| whole-order reranker (hbglacier/rrk/rr8full) | b | offline +0.077, rail +0.003, chain +0.026 | bench is analog-dense; hidden isn't |
| isomer physics (`big_isomer`) | b | best +0.0046, every override negative | the physics is already inside the leader |
| siteloc / fptwins / N-1c / cooccur / lotus | b | −0.002..+0.001 | no signal beyond the fused score |
| negmode | neg 7 % | +0.05..0.07 within, +0.004 LB | 29/400 molecules |
| fusion of public lines (`big_fusion`) | all | −0.001..−0.011 rank-1 | 71/142 notebooks are one byte-identical bundle |
| TTA of the scorer (`tta_feasibility`) | b | 0 rank-1 changes offline | rebuild cost, no signal |
| window 25→40 + λ (`topn`) | b, c | **+0.0171** NOT_TRAIN / +0.0182 CLEAN | not a failure — board expectation +0.004..+0.008 |
| rank prior 1/(i+2) (`next10`) | b | +0.0098 clean / +0.0127 NOT_TRAIN | one arithmetic character; queued |

Every row is consistent with one rule: **offline gains below ~+0.03 on the full-list scale are invisible
on the board** (SE 0.016). The buckets whose ceilings exceed +0.03 are exactly the ones no mechanism can
reach.

## 6. Top 3 buckets that clear +0.015 offline — and what the method has to be

Ranked by *evidence*, not by ceiling. #1 and #2 clear the bar offline; #3 does not.

1. **Ranks 2-5 (b): ceiling +0.048; GO offline, tie on board.** The method is a **whole-order reranker
   trained on the deployed list distribution** — all 25 candidates, rank 1 included, class-2-no-library
   rows targeted first (53 % of COCONUT truths live at 2-5), LIB gate kept. It already exists twice:
   `rr8full` reproduces **+0.026 MRR through the deployed chain** (top1 0.549→0.590, 175 fixes / 60
   breaks, `HANDOFF.md:2299-2311`) and the llgbm whole-order model gives **+0.077 on the hardbench** — but
   the rail version transferred at **+0.003** and the family's LB read was 0.455. The new part is not the
   architecture; it is training on the deployed list's own 8.5 %-at-2-5 distribution instead of an
   analog-dense bench. Expected capture 25-40 % of the ceiling = **+0.012..+0.019**; board expectation
   +0.004..+0.008.
2. **Ranks 6-25 (c): ceiling +0.029 to rank 1 / +0.007 into the top 3; GO offline via the 26-40
   headroom.** probe26 says the *produced* 26-50 is empty, but `topn` shows 93 truths enter the top 25
   when the rerank window is 40 with λ `[0.5, 1.0]`: **+0.0171** NOT_TRAIN [+0.0083, +0.0262],
   fix:break 15:7, +0.0182 CLEAN — the only clean ≥ +0.015 in the repo. The method is **fusion-pruned
   rescue**: keep the engine rows that fusion drops at 26-40, rescore them with the neural+GLACIER
   ensemble, and let them back into the 25. This is the one place where "new candidates at 6-25 cost
   ≤0.004" can actually pay. Board expectation +0.004..+0.008.
3. **Absent (a): ceiling +0.388 — NO-GO.** The only untried method is the cross-mass **analog retriever
   trained on Tanimoto positives at other masses** feeding gated graft with the consensus rule
   (parent reach 0.53 vs a 0.77-0.81 oracle, `HANDOFF.md:1323-1332`). It needs GPU, and deployed
   precision at novelty (4.4 % at rank 1 with parents ≥0.55 removed) must beat the false-insert cost
   before it is worth anything. Against that: 6 closed attempts, a measured slot ceiling of +0.005,
   and the truth already sitting in our pool at deep rank. Probability of clearing +0.015: **low**.

**Recommended spend instead:** finish the built frozen-cell items — VT2 two-step reach (+0.004..+0.008,
`HANDOFF.md:2467`), glsim after the leak fix (it must re-earn its GO), the `topn` λ+window patch, and the
parent-spectrum rescoring (+0.001 measured). Those are the only changes with a measured positive sign on
the current base.

---

### Reproduce

```
py -3.14 -X utf8 analysis/deepseek/budget_sim.py      # consolidate the 6 SIM shards
py -3.14 -X utf8 analysis/deepseek/budget_buckets.py  # buckets + src/class/mode/window
py -3.14 -X utf8 analysis/deepseek/budget_class.py    # class join + hidden reweighting
```
Outputs: `analysis/deepseek/work/budget/{sim_ranks,sim_truth,sim_rank_rows,sim_buckets,sim_buckets_class}.parquet`,
`bucket_tables.txt`, `class_tables.txt`.
