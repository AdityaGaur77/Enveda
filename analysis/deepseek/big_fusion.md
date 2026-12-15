# Big idea C — can fusing 2-3 different public 0.511 CASMI26 pipelines beat 0.511?

**Verdict: No. The public "0.511-class" lines are not different pipelines — 71 of 142 share a
byte-identical 59-cell frozen bundle, and the two odd-hash notebooks differ by exactly one code cell
each. Their rank-1 disagreements are sparse (the visible gates fire on a few % of molecules), and a
sparse disagreement makes every fusion rule *lose* rank 1. Measured on the leak-free hardbench:
fusion is −0.001 to −0.011 rank-1 at realistic firing rates, i.e. 1-5 molecules on the hidden test.
The only dense-disagreement partner available is the pipeline's own `frag_def` (MetFrag-lite)
channel, not a second public line; fusing it is a rail-widening that already exists in the codebase.**

All numbers below are on `work/hardbench/bench_hard.parquet` restricted to `truth_in_cap == True`
(**leak-free: sanpier validation split**), 2,842 molecules = 2,257 `np` + 585 `tims`. The visible-400
numbers are labelled **leaky/comparative** because the visible test duplicates enveda-180 train, and
in any case the saved CSVs turned out to be stub files (see §4).

---

## 1. Which lines are truly different? (FROZEN_B64 hashes + stage lists)

Decoded every `FROZEN_B64` blob in `ref_notebooks/**` + `ref_notebooks/new1130/**` + `kaggle/a511-nist`
and hashed the decoded JSON (`analysis/deepseek/fusion_struct.json`, produced by `_frozen.py`).

| frozen sha1 (first 12) | notebooks | decoded size | what differs |
|---|---|---|---|
| `6b2d1bd66ab5` | **71** | 373,731 B, 59 cells, 46 code | — the shared frozen pipeline |
| `7efe3b1833df` | 1 (`gloriachen0816/casmi26-r10-claw-maxzero`) | 374,142 B, 59 cells, 46 code | **cell 33 only**: adds `early_slot_fires`, `S_slot > 4.5` early-aggressive slot, `candidate_rel > 100` (was 150) |
| `04768728273c` | 1 (`heliosli/happy-to-make-the-dataset-public-if-helps`) | 373,520 B, 59 cells, 46 code | **cell 18 only**: E004 observer tweak |
| no `FROZEN_B64` blob | 69 | — | older-format notebooks, not 0.511-class |

So "different public pipelines" is a myth at the bundle level: the *entire* pipeline (candidate
generation, neural scoring, VT, ExtLib, PubChem merge) is one frozen blob. Every 0.511-class
difference lives in the **visible post-pipeline cells**, and there are only five distinct ones
(`diff511_report.md`, `r1map.md`):

1. AXV adduct gate (live in jiyuhao / dennis / sachchidanandadaki)
2. RR8 reranker (`V8='BOTH'`, live only in `listenj`)
3. a 3rd VT scorer
4. `NPX_LAM=0.27`
5. `_NPX_ALT_MIN=0.64`
6. (`new1130` batch only) ExtLib2 + `TAU 0.78/0.72` — the only rank-1-capable delta there.

That is why fusion can only ever combine *visible writer choices*, not independent evidence.

---

## 2. Idea 1 — rank-1 agreement vote across 2-3 public lines

**Mechanism.** Run 2-3 public notebooks; where they name the same candidate at rank 1, emit it;
otherwise keep the base leader. (HANDOFF §11-29 and `analysis/rank1_vote.py` already tried this on
2,842 bench molecules.)

**Oracle upper bound (leak-free).** On the bench, the two most-agreeing "lines" (rail writer B1 vs
promotion gate B2) agree on **0.747** of molecules; the oracle (either is right) beats the better
single by **+0.066** rank-1. But that ceiling is only reachable if the lines disagree on *different*
molecules. They don't — both writers fire on the same formula-isomer clusters.

**Realistic gain (leak-free, `fusion_sparse.py`).** Model a second line as "the rail writer applied
to a random f of molecules" (exactly what a sparse visible gate does). The rail changes rank 1 on
25.5% of molecules (213 fixes, 63 breaks, net +0.0665 if applied everywhere). At realistic firing:

| f (fraction the second line changes) | vote (= better single) | RRF(3) | cross-promote | RRF gain | cross gain |
|---|---|---|---|---|---|
| 0.02 | 0.457 | 0.456 | 0.456 | **−0.0009** | −0.0003 |
| 0.05 | 0.459 | 0.457 | 0.458 | **−0.0025** | −0.0011 |
| 0.10 | 0.462 | 0.458 | 0.460 | **−0.0047** | −0.0023 |
| 0.25 | 0.472 | 0.461 | 0.466 | **−0.0111** | −0.0054 |

**Why it differs from what failed:** it doesn't — it *is* the thing that failed. HANDOFF already
showed votes pay only at agreement 0.24-0.30 and pairs above 0.5 lose 0.03-0.08. My measurement
localises the mechanism: a sparse writer's fixes and breaks are concentrated in the same 575
molecules, so the vote is redundant and RRF re-orders noise.

**Cheap GO/NO-GO test (done, <1 min):** `analysis/deepseek/fusion_sparse.py`. Result: **NO-GO**.

---

## 3. Idea 2 — reciprocal-rank fusion (RRF) over the full 25-lists

**Mechanism.** RRF the two full candidate lists, `score = Σ 1/(3+rank)`, and take the top 25.

**Oracle upper bound (leak-free, `fusion_bench.py`).** Pair table on 2,842 bench molecules:

| A | B | rank-1 agreement | oracle r1 | best single r1 | RRF(3) | RRF w=0.6 | cross | oracle Δ |
|---|---|---|---|---|---|---|---|---|
| A_base | B1_rr8rail | 0.745 | 0.550 | 0.522 | 0.477 | 0.467 | 0.501 | +0.028 |
| A_base | B2_gate | 0.727 | 0.563 | 0.523 | 0.455 | 0.455 | 0.515 | +0.040 |
| B1_rr8rail | B2_gate | 0.747 | 0.589 | 0.523 | 0.514 | 0.516 | 0.529 | +0.066 |
| B1_rr8rail | B3_frag | 0.364 | 0.612 | 0.522 | 0.514 | **0.533** | 0.500 | +0.090 |
| A_base | B3_frag | 0.296 | 0.590 | 0.455 | 0.522 | 0.512 | 0.486 | +0.134 |

**Realistic gain (leak-free).** For the pairs that are actually two rank-1 writers (agreement 0.74-
0.75), RRF(3) is **below** the best single (0.514 vs 0.523; 0.477 vs 0.522). RRF only wins when the
partner is a genuinely different engine (B3_frag, agreement 0.36), which is not a public line.

**Why it differs from what failed:** RRF is a re-ordering of the same candidate list; it cannot
recover a truth that is absent from both lists, and 40-45% of truths are absent. It also loses the
base's confident rank-1 in the process (the 63 breaks).

**Cheap GO/NO-GO test (done, <1 min):** `analysis/deepseek/fusion_bench.py`. Result: **NO-GO** for
public-line pairs.

---

## 4. Idea 3 — fuse with a genuinely different *channel*, not a different line

**Mechanism.** The frozen bundle already computes `frag_def` (MetFrag-lite) per candidate. The shipped
rail only re-orders the leader-formula group with `rr8`. Widen it: RRF the deployed rail order with
the `frag_def` order over the whole list.

**Oracle upper bound (leak-free).** `B1_rr8rail` vs `B3_frag`: agreement 0.364, oracle +0.090 rank-1;
the 3-line ceiling over the best single is +0.066 (`fusion_bench.py`). This is the *only* pair in the
whole study with dense disagreement — because it compares two different scorers, not two copies of one.

**Realistic gain (leak-free, `fusion_c3.py`, 2,000-boot CI).** RRF weight 0.6, pooled:

| stratum | n | Δ rank-1 | 95% CI | Δ MRR25 |
|---|---|---|---|---|
| np | 2,257 | +0.0111 | 0.0018 … 0.0204 | +0.0056 |
| tims | 585 | +0.0479 | 0.0274 … 0.0684 | +0.0378 |
| pooled | 2,842 | **+0.0186** | 0.0106 … 0.0271 | +0.0122 |

At weight 1.0 the np stratum flips negative (−0.008), so 0.6 is the safe setting. Converting a
rank-1 *rate* to score: Δ × 0.440 ⇒ **≈ +0.008 pooled** (tims-heavy test ⇒ up to +0.021). This is the
only arm in the study that clears the +0.004 "one molecule" bar, and it is still short of the +0.015
gold target unless the hidden test is tims-heavy.

**Why it differs from what failed:** it is not a vote between lines and not a neural re-ranker (the
class that always lost on LB). It is a cheap, in-cell, non-neural reweight of a score the pipeline
already produces. **Caveat:** this overlaps the known "RR8 score over the whole list" result
(`analysis/rerank_rail.py`, +0.033 MRR) and is therefore not new — it is a re-derivation, and the
whole-order *model* swap was already a no-go (HANDOFF line 1176).

**Cheap GO/NO-GO test (done, ~2 min):** `analysis/deepseek/fusion_c3.py`. Result: **GO as a rail-
widening, NO-GO as "fusion of public pipelines"** — because the second list is not a public line.

---

## 5. Could 2 lines run within 9 h on a T4?

Yes, trivially — and that is the trap. Because 71/142 notebooks share the identical frozen bundle,
running two "lines" means running the frozen 59-cell pipeline **once** and branching only the visible
post-cells (seconds to minutes each). Cost ≈ **1.0-1.2× one line**, far under the 9 h cap (the shipped
0.511 pipeline already fits: HANDOFF line 998). Feasibility is not the blocker; the negative gain is.

---

## 6. Rank-1 disagreement on the visible test from saved outputs

There are **no usable saved outputs**. The 141 notebooks in `ref_notebooks/` carry 0 saved outputs
(all `outputs: []`), and the six 400-row `submission*.csv` files are **stub/commit-mode files**:

| file | rows | unique SMILES | ethanol (`CCO`) rows |
|---|---|---|---|
| `out_base_v29/submission.csv` | 400 | 13 | 388 (97.0%) |
| `phys_smoke/submission.csv` | 400 | 13 | 388 (97.0%) |
| `klogs/casmi26-nn480-v2np/submission.csv` | 400 | 13 | 388 (97.0%) |
| `sub_casmi26-v52-frag10/submission.csv` | 400 | 13 | 388 (97.0%) |
| `sub_casmi26-v54-check/submission.csv` | 400 | 13 | 388 (97.0%) |

Pairwise rank-1 agreement across all ten 400-row files is **0.998-1.000** with oracle Δ **+0**
(`fusion_test.py`). So the saved outputs give **zero** rank-1 disagreement — the estimate must come
from the bench, which is what §2-§4 do. (The 12 non-ethanol rows are the only real candidates and
they are identical across files.)

---

## 7. Answer to the five questions, in order

1. **Which lines are truly different?** None of the 0.511-class ones. 71/142 share `6b2d1bd66ab5`;
   the two odd hashes (`7efe3b1833df`, `04768728273c`) differ by one code cell each; 69 have no
   frozen blob. Differences are visible post-cells only.
2. **Can 2 run in 9 h on a T4?** Yes — 1.0-1.2× the cost of one line, since the frozen bundle runs once.
3. **Which fusion rule?** Neither rank-1 vote nor RRF helps for public-line pairs: at realistic
   sparsity both lose −0.001 to −0.011 rank-1. The only rule that pays is RRF(weight 0.6) of the
   deployed rail with a *different scorer* (`frag_def`), +0.0186 rank-1 pooled.
4. **Gain from rank-1 disagreement on visible test lists?** Zero — the saved CSVs are stubs
   (97% ethanol, 13 unique SMILES), so there is no visible disagreement to measure.
5. **Best offline test run (<3 h):** `fusion_c3.py` (leak-free) ⇒ **+0.0186 rank-1 pooled
   (CI 0.0106-0.0271), +0.0479 on tims, ≈ +0.008 score equivalent** — a rail-widening, not a fusion
   of public pipelines, and already partly known.

**Bottom line:** fusing different public 0.511 pipelines cannot beat 0.511. They are one pipeline;
their rank-1 errors are correlated; every fusion rule loses at the firing rates those lines actually
have. The +0.015 gold target is not reachable this way.

---

### Files produced by this job (all under `analysis/deepseek/`)
- `fusion_struct.json` — per-notebook frozen hash + stage signature
- `_frozen.py`, `_blobs.py`, `_blobdiff.py`, `_counts.py`, `_odd.py` — hash / diff helpers
- `fusion_bench.py` — pair/trio oracle + RRF/cross on the leak-free bench
- `fusion_sparse.py` — sparse-writer fusion test (the vote/GO-NO-GO)
- `fusion_sparse_oracle.py` — sparse oracle ceiling + visible-400 stub audit
- `fusion_c3.py` — RRF(rail, frag_def) with bootstrap CI (the best-idea test)
- `fusion_test.py` — visible-400 saved-output audit (leaky/comparative)
