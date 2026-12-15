# ABSENT — where the 39-44 % missing truths are, and whether a cheap structural rescue exists

Read: `TASK_ABSENT.md`, `budget.md` (item 4 ledger and the 1/rank arithmetic), `big_depth`,
`big_presence`, `big_identity`, `big_posiso`, `big_class3`; the v66 SIM shards
(`work/out_v66-sim0..5`), `work/hardbench/`, and `analysis/deepseek/work/{adduct1_gain,adduct1_train,
big_depth_bench,big_depth_windows,big_presence_stage2,big_identity_residual}.json`.

## Verdict: **NO-GO**

No cheap structural rescue clears the bar. The bucket splits into two populations that the
closed-attempt ledger has already measured, and neither is a structure the six attempts missed:

1. **In generation (small at hidden scale).** The leak-free SIM's 4 absent truths are 1 not-generated,
   2 wrong-formula, 1 right-formula-wrong-structure — all four known structures that *are* in the pool
   (by InChIKey and by SMILES). At hidden scale this population is tiny: `big_identity` leaves **2 of the
   4,243** class-3 structures unexplained, and `adduct1` finds a wrong-formula top-1 on **41/1,960 = 2.09 %**
   of molecules, of which 37 have the truth's mass inside 10 ppm.
2. **In ordering, at depth (this is the whole bucket).** `big_identity` finds **894/894** timsTOF class-3
   truths in the pool; `big_presence` finds **2,389/2,623** np truths inside the PubChem ±10 ppm tier. The
   truth is at **median rank 622** of a **median 14,034-row** tier window under the best held-out spectrum
   scorer (`big_depth`), and the frozen merge gives that channel **5 slots**.

The only rescue with a measured positive sign is the deep-tier rescorer, and its deployable value is
**+0.0048 MRR [95 % CI +0.0004, +0.0106] through the 5-slot merge** — 1.2 % of the 0.388 bucket and below
the +0.008 tie band. The full-slot ceiling is **+0.0117 [+0.0020, +0.0244]** at 25 slots, still below +0.015
and not implementable without evicting real candidates.

| rescue | measured size (MRR / board points) | 95 % CI | what blocks it |
|---|---|---|---|
| R1 cap per window size | **+0.0000** under the shipped ordering; **+0.0068** upper bound with a leak-free rerank of the 61-row list | +0.0049 … +0.0089 | the cap is not what removes the truth — it sits at order 61-466, and raising the cap to 500 admits it without moving it into the top 25 |
| R2 formula-level adduct re-voting | **+0.0000** | 0 … 0 | fires on 4/1,960 = 0.20 % of molecules and moves no rank |
| R3 two-pass retrieval | **+0.0048** through the 5-slot merge; **+0.0117** at 25 slots | +0.0004 … +0.0106 (5 slots) | equals `big_depth`, already NO-GO; the second pass only rescores what pass 1 reached (parent recall 0.53 against a 0.77-0.81 oracle) |

Arithmetic of the bar (board is 1/rank, `budget.md` §1): absent ceiling = **+0.388**. Clearing the
**+0.008** tie band needs **5.3 %** of the bucket recovered *at rank 1* (2.06 % of all molecules); clearing
**+0.015** needs **10.0 %** of the bucket at rank 1 (3.87 % of all molecules). The best measured deliverable
is **1.24 %** of the bucket. **NO-GO.**

---

## 0. Instruments — and what the SIM cannot tell us

| instrument | n | what it measures | why it is the right one here |
|---|---|---|---|
| v66 SIM (`SIM_DETRAIN=1`, leak-free) | 694 molecules / 26,552 candidate rows | the real 0.51x pipeline, per-channel ranks, the 4 absent truths | the only place the **actual final-25 stage** is instrumented, but detraining leaves truths in the pool: absent share **0.58 %** vs hidden **38.8 %** |
| `work/hardbench/baseline_ranks.parquet` | 2,932 holdout molecules | the 60-cap elasticity, truth position in the window, per-scorer capture | leak-free candidate lists, but its truths are competition-train structures, so `rr8` is leak-inflated and only `frag_def` is clean |
| `big_depth_bench.json` + `big_depth_windows.parquet` | 100 held-out timsTOF class-3 truths | full-window rank of the truth in the 55.9 M PubChem tier (popularity / spectrum / blend) | the only full-window instrument; held out by construction (`best_validation_model.pt`) |
| `adduct1_{gain,train}.json` | 1,960 molecules / 275,810 structures | formula/adduct re-voting hits and misses | direct measurement of rescue R2 |
| `big_identity_residual.json`, `big_presence_stage2.json` | 4,243 / 2,623 truths | is the truth in the pool at all? is it in the tier? | sizes the "not generated" and "in pool" populations |

The SIM is **conditional**: 99.4 % recall@25 vs the hidden 55.8-60 %, MRR 0.729 vs 0.481. Its absent
share (4/694 = **0.58 % [0.14, 1.15] %**) is 66× smaller than the hidden 38.8 %. Its 4 cases are used for
*mechanism*, never for *share*. The share comes from the hidden instruments in §1b.

---

## 1. Where the absent truth is

### 1a. The 4 SIM-absent truths (mechanism only)

| mid | src | truth formula | mass | candidate rows | distinct candidate formulas | truth formula present? | truth key present? | truth in pool (key / SMILES) | mechanism |
|---|---|---|---|---|---|---|---|---|---|
| `m_s8f7c9` | lib | C8H16O | 128.120 | **0** | 0 | no | no | yes / yes | **not_generated** |
| `m_s6c589` | lib | C43H49FN2O12 | 804.327 | 25 | 15 | no | no | yes / yes | **wrong_formula** |
| `m_sca3f6` | lib | C19H21NO4 | 327.147 | 40 | 10 | no | no | yes / yes | **wrong_formula** |
| `m_sf133d` | np | C18H16O6 | 328.095 | 40 | 1 | **yes** | no | yes / yes | **right_formula, wrong_structure** |

Mechanism counts: `{wrong_formula: 2, not_generated: 1, right_formula_wrong_structure: 1}`.

- **Three of the four do not even produce the truth formula among their candidates**, although the formula
  is available in the pool window (282 / 1 / 247 same-formula rows inside ±10 ppm for `m_sf133d` /
  `m_s6c589` / `m_sca3f6`). The fourth (`m_sf133d`) produces the right formula but a different structure.
- All four truths are present in `pool_meta` by both raw key and identical SMILES: this is a *candidate
  generation* failure, not a catalogue gap, exactly as `big_identity` found at hidden scale.

### 1b. Hidden scale — the bucket is ordering, not coverage

| population | measurement | source |
|---|---|---|
| truth present in the 710 k pool (class-3 timsTOF) | **894/894**, identical SMILES, 0.000 ppm | `big_identity_residual.json` |
| class-3 truths still unexplained after the raw/canonical key fix | **2 / 4,243 = 0.05 %** | `big_identity_residual.json` |
| truth present in the PubChem ±10 ppm tier (np) | **2,389 / 2,623 = 91.1 %** | `big_presence_stage2.json` |
| candidate keys in the tier window vs the pool window | median **4,255** PubChem keys vs **43** pool keys | `big_presence_stage2.json` |
| wrong-formula top-1 | **41 / 1,960 = 2.09 %** | `adduct1_gain.json` |
| of those, truth mass inside 10 ppm (an adduct-shift error) | **37 / 41** | `adduct1_gain.json` |
| known adduct shifts that fit at 10 ppm (train) | **97.3 %** (2.7 % miss) | `adduct1_train.json` |

So the hidden absent bucket decomposes roughly as: **≤0.05 % not generated (2 of the 4,243 class-3
structures), ≤2 % wrong formula/adduct (41/1,960 molecules with a wrong-formula top-1 = ≤5.4 % of the
bucket), and the rest present in the pool or the tier and outside the 25 slots**. The SIM's 50 %
wrong-formula share is a 4-sample artefact and must not be used. The population counts are per molecule or
per class-3 structure, not per bucket — that is why the two small channels are quoted as ceilings.

---

## 2. Rank histogram, window histogram, and which scorer ranks the truth highest

### 2a. The SIM's own cut never binds

| channel | ≤1 | ≤5 | ≤25 | >25 | median |
|---|---|---|---|---|---|
| `v_rank` (neural/vector) | 0.917 | 0.993 | **1.000** | 0.000 | 1 |
| `e_rank` (engine/fingerprint) | 0.081 | 0.100 | 0.107 | 0.893 | 99 |
| `pc_rank` (PubChem prior) | 0.000 | 0.000 | 0.000 | 1.000 | 99 |
| `fused_rank` | 0.254 | 0.981 | **0.999** | 0.001 | 2 |
| `final_rank` | 0.546 | 0.965 | **1.000** | 0.000 | 1 |

- **689 / 690** truth rows are inside the fused top 25; the single exception is at `fused_rank` 30 and
  still reaches the final 25. The 25-cut removes **zero** SIM truths.
- Best-channel rank: **`v_rank` 685 / `e_rank` 5 / `pc_rank` 0**; median best rank 1, p99 3.2.
- Score margin to the rank-25 candidate (negative = truth above the line): p5 **−0.350**, p50 **−0.202**,
  p95 **−0.157**. The truth is nowhere near the cut line: **not a cheap nudge, already inside.**

This is the central negative result: on the SIM the first-stage score is *far above* the cut, so there is no
"close to the line" population to rescue. The identical pattern holds on the truth rows' other channels
(GL score: truth median rank 1, top-25 98.8 % on 674 rows; ICE exists on only 11 rows and is median rank 5).
`lib_max` ties every candidate within a molecule (it is a molecule-level library score), so its rank is
degenerate and is not a discriminator.

### 2b. `big_depth`: rank histogram of the truth inside the PubChem tier (n = 100)

| bin | popularity | spectrum model | blend |
|---|---:|---:|---:|
| ≤25 | 2 | **10** | **11** |
| 26-60 | 2 | 8 | 13 |
| 61-200 | 3 | 17 | 11 |
| 201-500 | 5 | 10 | 16 |
| 501-1k | 6 | 17 | 13 |
| 1-3k | 29 | 22 | 20 |
| 3-10k | 44 | 13 | 14 |
| >10k | 9 | 3 | 2 |

Median rank: popularity **3,297**, spectrum model **622**, blend **491**.

### 2c. Window-size histogram (structures inside ±10 ppm)

| window rows | <5k | 5-8k | 8-12k | 12-16k | 16-20k | >20k |
|---|---:|---:|---:|---:|---:|---:|
| `big_depth` tier | 5 | 8 | 25 | 21 | 17 | 24 |
| `hardbench` 710 k pool (all) | p10 8 · p50 58 · p90 241 · max 715 |

The tier window is **p50 14,034 rows / p50 11,534 unique keys** (p90 24,488); the pool window is 58 rows at
the median. The bucket lives in the first row of that table, not the second.

### 2d. Which scorer ranks it highest, and is it near the cut?

| instrument / population | best scorer | rank evidence | near or far? |
|---|---|---|---|
| SIM truth rows (n=690) | neural/vector `v_rank` (685/690 best) | top-25 100 %, margin −0.20 | **already inside** — nothing to rescue |
| hardbench cut truths (n=90) | `frag_def` (MetFrag-lite, **leak-free**) 0.733 top-25; `rr8` 0.689 (leak-inflated); `pop` 0.644; `nn_ens` 0.044 | median rank 12 of the 61-row list | **mixed**: median 45 ranks beyond the cap, 26.7 % within 20 |
| `big_depth` tier (n=100) | blend 44/100 best, model 38, popularity 18 | median 491-622 of ~14 k | **far** — needs a new scorer, not a cap |

The neural fingerprint ensemble (`nn_ens`) is the *worst* ranker of the hardbench cut truths (4.4 % top-25);
the spectrum/loss score `frag_def` is the best. The deployed deep channel, by contrast, is exactly the
spectrum model — and `big_depth` already measured it at 10 % top-25 / median 622.

---

## 3. The cap is not what removes the truth

`work/hardbench` cuts the pool window at 60 with the v19 engine proxy (truth always kept, `truth_in_cap`
records whether the proxy would have kept it).

| cap | truths admitted | of which in the top 25 | delta vs cap 60 |
|---:|---:|---:|---:|
| 60 | 2,842 | 2,709 | +0 |
| 100 | 2,886 | 2,709 | **+0** |
| 150 | 2,914 | 2,709 | **+0** |
| 200 | 2,918 | 2,709 | **+0** |
| 300 | 2,929 | 2,709 | **+0** |
| 500 | 2,932 | 2,709 | **+0** |

- **90 / 2,932 = 3.07 % [2.49, 3.72] %** of truths are cut at 60.
- Their position in the same engine ordering: **p50 105, p90 237, max 466** (window p50 247).
- Median overshoot beyond the cap **45 ranks**; 26.7 % within 20, 50.0 % within 45.
- Raising the cap to 500 admits all 2,932 truths and still moves **zero** into the top 25, because the cap
  admits them at order 61-466 rather than reordering them.

Direction of the error: **the missing truths are not blocked by a cap of the wrong size; they are ranked
below it.** A cap change alone is a no-op by construction.

---

## 4. The three named rescues, sized with a CI

### R1 — cap per window size

- **Same ordering:** +0.0000 (exact, not a sample estimate: every cap ≥ 60 adds 0 truths to the top 25).
- **Cap + a leak-free rerank** of the 61-row list by `frag_def`, with the newly admitted candidates assumed
  exchangeable with the 60 already there:

| cap | projected truth rank (median) | P(top-25) | board MRR | 95 % CI |
|---:|---:|---:|---:|---|
| 60 | 12 | 0.733 | **+0.0068** | +0.0049 … +0.0089 |
| 100 | 19 | 0.600 | +0.0057 | +0.0038 … +0.0078 |
| 200 | 38 | 0.422 | +0.0047 | +0.0028 … +0.0068 |
| 500 | 93 | 0.222 | +0.0040 | +0.0021 … +0.0062 |

The number **falls** as the cap grows: the extra candidates dilute the rerank. This is a *reranker* win,
not a cap win, and it is an **upper bound** — the 61-466 rivals were never scored (only the ≤61-row list is
on disk). The realistic version is **not measurable** with the artefacts in the repo.

Scale check: hardbench's cap only ever addresses 3.07 % of molecules, i.e. **7.9 % of the 0.388 absent
bucket**; a perfect fix of the whole channel tops out at +0.0119, and the measured upper bound is +0.0068.

### R2 — formula-level re-voting across adducts

Measured, not modelled (`adduct1_gain.json`, 1,960 molecules):

- fires on **4 / 1,960 = 0.20 %** of molecules; truth moved into ranks 2-5 twice; **MRR gain 0.000**.
- wrong-formula top-1: **41 / 1,960 = 2.09 %**; of those **37** have the truth's mass inside 10 ppm — the
  addressable population — and the re-vote converts **4** of the 37.
- train adduct fit: 97.3 % of known shifts land inside 10 ppm, 2.7 % miss.

**Size +0.0000 [+0.0000, +0.0000].** No CI is needed for a zero, but the fire rate's 0.20 % is the ceiling
of any rescue that only reranks the existing candidate list by adduct.

### R3 — two-pass retrieval

Two passes can only rescore what pass 1 reached.

- Pass-1 parent recall on the class-3 panel is **0.53** against a **0.77-0.81** oracle (`big_class3` §Idea 3,
  graft study) — a multi-day GPU retriever, not a cheap structural change.
- The second pass is the **VT2 two-step** cell, already GO at **+0.004…+0.008** on the *2-25 bucket*, not on
  the absent bucket; `big_class3` measures 12/12 recorded misses closed under caps.
- As a deep-tier rescue it collapses to `big_depth`: spectrum model top-60 **0.18** vs popularity **0.04**,
  top-200 **0.35** vs **0.07**, MRR@25 **0.0302**.

| variant | board MRR | 95 % CI |
|---|---:|---|
| spectrum-only, 5-slot merge (deployable) | **+0.0048** | +0.0004 … +0.0106 |
| blend, 5-slot merge | +0.0031 | +0.0000 … +0.0075 |
| spectrum-only, all 25 slots (not deployable) | +0.0117 | +0.0020 … +0.0244 |
| blend, all 25 slots | +0.0091 | +0.0023 … +0.0192 |

All five numbers are `big_depth`'s already-published NO-GO, reproduced with CIs: the deployable channel is
**+0.0048**, and even the illegal full-slot ceiling is **+0.0117 < +0.015**.

---

## 5. What the bar would require

| target | bucket fraction recovered at rank 1 | share of all molecules | best measured |
|---|---:|---:|---:|
| +0.008 (tie band) | 5.31 % | 2.06 % | **1.24 %** of the bucket (R3, 5 slots) |
| +0.015 (gold) | 9.96 % | 3.87 % | **1.24 %** |

To clear +0.008 with the deep channel alone, the tier scorer's MRR@25 would need to be **≥ 0.0206** *with
all 25 slots given to the tier* (it is 0.0302, but only 5 slots exist); to clear +0.015 it would need
**≥ 0.0387**, above the measured 0.0302 and still dependent on evicting real candidates.

**Verdict: NO-GO.** There is no cheap structural rescue left in the absent bucket. The two structural
options the six closed attempts did not try are now sized: cap changes are a mathematical no-op (R1: 0
under the shipped ordering, +0.0068 upper bound with a different reranker), and adduct re-voting is
measured at exactly zero (R2). The third (R3) is the deep PubChem rescorer, which is `big_depth` again:
deployable **+0.0048**, ceiling **+0.0117**. Closing the bucket needs a materially better tier scorer
(MRR@25 ≥ 0.0206 at 25 slots) plus more than 5 slots — a new model and a new channel, not a structural
tweak.

---

## 6. Reproduce

All commands are direct script files (the shell here mangles quoted `-c`). Working directory is the repo root.

```
py -3.14 -X utf8 analysis/deepseek/absent_all.py      # sections A-F, writes work/absent/absent_anatomy.json
py -3.14 -X utf8 analysis/deepseek/absent_scores.py   # SIM per-channel ranks of the truth
py -3.14 -X utf8 analysis/deepseek/absent_ci.py       # bootstrap CIs for R1/R2/R3
py -3.14 -X utf8 analysis/deepseek/absent_math.py     # bucket-bar arithmetic and cap projection
```

Artefacts: `analysis/deepseek/work/absent/{absent_all2.txt,scores.txt,ci.txt,absent_four.parquet,
absent_anatomy.json}`; inputs `analysis/deepseek/work/budget/sim_{ranks,rank_rows,truth}.parquet`,
`work/hardbench/baseline_ranks.parquet`, `analysis/deepseek/work/big_depth_{bench.json,windows.parquet}`,
`analysis/deepseek/work/adduct1_{gain,train}.json`.

Caveats that bound the numbers: (i) the SIM cannot size the bucket (0.58 % vs 38.8 %); (ii) hardbench
truths are competition-train structures, so `rr8` is leak-inflated and only `frag_def`/`pop` are clean;
(iii) `bench_hard.parquet` stores only the ≤61-row capped list, so no full-window rerank of ranks 61-466 is
computable from disk; every R1 number is therefore an upper bound; (iv) the `big_depth` population is
timsTOF class-3 only — the np half of the bucket is not covered by its 100 truths.
