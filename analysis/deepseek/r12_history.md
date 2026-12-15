**Copying a newer public notebook (13 wins / 3 losses), rank-1 swap-or-lock tweaks (2 wins / 4 losses, mean −0.000, never worse than −0.008), and switching a stage off (2 / 5, but holding the single largest arm gain, +0.009) are the only change types with anything resembling a positive board record — and only the first one repeats.**

Everything else is a losing ticket. 256 one-knob arms across four independent ladders (ours 162, alexchilton 79, mohammed 11, banany 4) produced **16 wins above +0.002, a mean of −0.007, and a ceiling of +0.009**. That is 6.3% wins, and the ceiling is 2.25 rank-1 flips (0.004 each) — **so the best one-knob result in this entire campaign is worth about two molecules.**

---

# Defaults rejected

The obvious moves here are the ones every Kaggle write-up recommends, and the record kills most of them outright:

1. **"Tune the fusion weight / lambda."** The default reliable lever. 58 arms, 5 wins, 25 losses, mean −0.005, best +0.007. Every fusion win we ever got (+0.006 engine-2 RRF at 0.400, +0.003 GLACIER 1.25 at 0.456, +0.007 ensemble-mean at 0.452) was obsolete within two weeks because the base notebook changed. Rejected as a *program*; keep as a one-slot probe.
2. **"Add a new candidate source to raise recall."** 80 arms, 3 wins (3.8%), 52 losses, mean −0.010, worst −0.067. MIST, RR8, extlib2, graft, FRIGID, vt2, Source C, Source D, NPL, negative-mode MetFrag: all tied or lost. Rejected — the pipeline is not short of candidates, it is short of the *right* candidate, and an extra source mostly adds wrong ones at ranks 2-5.
3. **"Popularity / NP-likeness / family priors help natural products."** 32 arms, 1 win, mean −0.013, worst −0.163. The board refuted it directly: `p524pop` = 0.460 vs 0.524 (−0.064) promoting the more-popular same-formula isomer. Rejected.
4. **"Rank-1 swaps are the risky move, leave rank 1 alone."** Backwards. Rank-1 swap/lock is the *safest* type in the whole history: 18 arms, worst −0.008, mean −0.000, and it contains the +0.008 V18 promotion.
5. **"Use mean delta per type."** Rejected as a summary: one wrong-image copy (`p494`, page 0.494 → 0.122) drags the copy mean from +0.003 to −0.014. Everything below is split by *why* the copy was made, not by the raw mean.
6. **"A 0.001–0.002 move is a result."** Rejected. Public LB ≈ 125 molecules; a rank-1 → rank-2 flip costs 0.5/125 = 0.004. The tie band is therefore **±0.002** and a "win" must exceed it.
7. **"alexchilton's 79 arms are the authoritative superset."** Rejected as a substitute for our own log: his base was 0.527 on ~130 molecules and his +0.004 arms sit at 0.450–0.505, a different regime. Used only as an independent replication of the win *rate*.

---

# 1. What the board can physically resolve

| event | board move |
|---|---|
| truth rank 1 → rank 2 (one molecule) | 0.0040 |
| truth rank 2 → rank 3 (one molecule) | 0.0013 |
| truth rank 3 → rank 4 (one molecule) | 0.0007 |
| truth rank 10 → rank 13 (one molecule) | 0.0002 |
| truth falls off the 25-list from rank 25 | 0.0003 |
| one rank-1 slot wrong on 10 of 125 molecules | 0.040 |

So a delta of 0.001–0.002 is one molecule crossing rank 2 → 3, or three molecules crossing rank 3 → 4. It is not evidence. This is why every claim below is bucketed at ±0.002, and why the jitter rule matters:

* `HANDOFF` §12-07: *"cheap fragmentation = jitter artefact … Rule: every offline arm needs a random-jitter control."*
* The placebo exists (`kaggle/vt509-nist-shuf`, `kaggle/p500/shuffle_cell.py` — uniform per-molecule permutation with `expected_multiplier = S(n)/n = 0.152638` at n = 25) and was **pushed but never submitted**, so our own record has no scored null. Tie-averaged MRR@25 is convex in rank, so a permutation of near-ties gains ≈ +0.003 for free. **Nothing in this table below +0.003 should be read as a gain, and nothing at all can be attributed to a mechanism without a jitter control.**

---

# 2. Our own record

Sources: Kaggle API, 200 rows, 2026-10-04 → 2026-12-09 (the CLI caps at 200; page 2 returns duplicates), plus 8 rows reconstructed from `EXPERIMENTS.md`/`HANDOFF.md` for 2026-10-03 and early 2026-10-04, which predate the cap. 208 submissions total, 200 scored, 8 unresolved (appendix). Full per-row table: `work/r12_history.csv`.

Base for each row is the config it was built on, so `delta` is that one change against its own base — not against 0.531.

## By change type (185 arm + copy rows; probes, duplicates and the reference run excluded)

| type | n | wins | ties | losses | mean Δ | best | worst |
|---|---|---|---|---|---|---|---|
| copy of public notebook | 23 | **13** | 7 | 3 | −0.014 | **+0.026** | −0.370 |
| rank-1 swap / lock | 11 | 1 | 6 | 4 | −0.001 | +0.008 | −0.008 |
| rank 2-5 insert | 1 | 0 | 0 | 1 | −0.013 | −0.013 | −0.013 |
| tail insert | 2 | 0 | 1 | 1 | −0.002 | +0.000 | −0.004 |
| new candidate source | 57 | 1 | 17 | 39 | −0.011 | +0.003 | −0.067 |
| reweight / fusion λ | 27 | 3 | 11 | 13 | −0.006 | +0.007 | −0.052 |
| stage off | 9 | 2 | 2 | 5 | −0.005 | **+0.009** | −0.038 |
| popularity / prior | 21 | 1 | 11 | 9 | −0.015 | +0.003 | −0.163 |
| other (stacks, structural) | 34 | 3 | 19 | 12 | −0.004 | +0.005 | −0.032 |
| **all** | **185** | **24** | **74** | **87** | **−0.009** | +0.026 | −0.370 |

Read the copy row with `p494` removed: 22 rows, mean **+0.003**, 13 wins, worst −0.020. The −0.370 is a wrong-docker-image run, not a change.

## Every arm that beat its base by more than +0.002 (11 rows, 9 distinct findings)

| date | name | base → score | Δ | type | change |
|---|---|---|---|---|---|
| 10-11 | v51-icenogl | 0.434 → 0.443 | **+0.009** | stage off | ICEBERG only where GLACIER is blind |
| 10-08 | v47-prv18 | 0.424 → 0.432 | +0.008 | rank-1 lock | PubChem top → rank 1 if (S>6 and pop≥5) or rel>250 |
| 10-15 | v58-ens-ft2 | 0.445 → 0.452 | +0.007 | reweight | GLACIER ensemble = mean(stock, ft v2) |
| 10-05 | e7-alpha10 | 0.394 → 0.400 | +0.006 | reweight | engine-2 RRF weight 0.6 → 1.0 |
| 10-11 | v51-v14 / -lib / -eng4 | 0.434 → 0.439 | +0.005 | other | fuse80 + ICEBERG-where-blind, then +shield / +eng4 |
| 10-06 | v45-ice0 | 0.420 → 0.424 | +0.004 | stage off | ICEBERG off entirely |
| 10-03 | exp-pop2 | 0.411 → 0.414 | +0.003 | popularity | popularity weights doubled |
| 10-17 | v60-q-gl125 | 0.453 → 0.456 | +0.003 | reweight | GLACIER weight 1 → 1.25 |
| 10-28 | p464-gl125-nn | 0.470 → 0.473 | +0.003 | new source | sanpier neural RRF re-order on final lists |

The three `v51-v14*` rows are one +0.005 finding submitted three ways. **No arm in 162 ever moved the board by more than 0.009, and none of the nine survived the next public base.**

## Copy fidelity: all our gains were catch-up, not edge

| copy made against | n | mean board Δ | mean fidelity (score − page) |
|---|---|---|---|
| a **newer** notebook than our best | 14 | **+0.007** | +0.000 |
| the same / an older notebook | 9 | −0.045 | −0.046 |

17 of 23 copies reproduced the page score **exactly**. Two beat it (`v44` +0.003, `p464-gl125` +0.006 — and the second was a copy plus our own GLACIER ensemble, not a pure copy). Four fell below, every one an environment fault: `p482`/`p482-img` −0.021 (docker image), `p494` −0.372 (wrong image), `p510` −0.007 (unexplained).

So the +0.007 mean on fresh copies is **our own gap being closed**, measured with perfect fidelity. It is a real board gain and a zero-information result: it says the public frontier was ahead of us, not that we found anything.

---

# 3. The public notebooks' own arm tables (same treatment)

`work/r12_history_ext.csv`: alexchilton 79 arms, mohammedhasanabdulla 11, banany338 4.

| type | n | wins | ties | losses | mean Δ | best | worst |
|---|---|---|---|---|---|---|---|
| rank-1 swap / lock | 7 | 1 | 6 | 0 | **+0.001** | +0.004 | −0.001 |
| tail insert | 9 | 0 | 7 | 2 | −0.001 | +0.001 | −0.003 |
| new candidate source | 23 | 2 | 8 | 13 | −0.007 | +0.004 | −0.024 |
| reweight / fusion λ | 31 | 2 | 17 | 12 | −0.005 | +0.006 | −0.047 |
| popularity / prior | 11 | 0 | 6 | 5 | −0.009 | +0.000 | −0.035 |
| other | 13 | 0 | 10 | 3 | −0.005 | +0.000 | −0.029 |
| **all external** | **94** | **5** | **54** | **35** | **−0.005** | +0.006 | −0.047 |

Their five wins: extlib overlay TAU **+0.006**, `APRIOR _AP_KEEP1` off **+0.004** (rank-1 lock), N-1c LAM **+0.004**, custom `w_top`/`w_mid` **+0.004**, engine-2 GBM `max_depth` **+0.004**. Four of the five are mechanisms we also found: a rank-1 guard, a weight, a source threshold.

Their losses are the same losses: retraining the scorer (`fe_A`/`fe_D`, −0.017…−0.024), `NEURAL_WEIGHT`/offset (−0.020…−0.047), `V8` mass mode (−0.020), PubChem join (−0.035), re-enabling a stage the author disabled (−0.015), mass calibration (−0.016), extra adducts (−0.016).

mohammed's headline is the honest summary of the whole exercise: *"every gain came from switching to a stronger public base; every small weight tweak on a tuned public notebook did nothing or hurt"* — 0 wins in 11, and banany's 4 experiments all reported as exact ties.

## Combined

| type | n | wins | ties | losses | mean Δ | win % |
|---|---|---|---|---|---|---|
| copy of public notebook | 23 | 13 | 7 | 3 | −0.014 | 56.5 |
| rank-1 swap / lock | 18 | 2 | 12 | 4 | −0.000 | 11.1 |
| tail insert | 11 | 0 | 8 | 3 | −0.001 | 0.0 |
| new candidate source | 80 | 3 | 25 | 52 | −0.010 | 3.8 |
| reweight / fusion λ | 58 | 5 | 28 | 25 | −0.005 | 8.6 |
| stage off | 9 | 2 | 2 | 5 | −0.005 | 22.2 |
| popularity / prior | 32 | 1 | 17 | 14 | −0.013 | 3.1 |
| other | 47 | 3 | 29 | 15 | −0.004 | 6.4 |
| **all** | **279** | **29** | **128** | **122** | **−0.008** | 10.4 |

Excluding copies, the arm rate is **16 wins in 256 arms = 6.3%**, mean −0.007. Two labs, two bases, one number. The copy row's −0.014 mean is the wrong-image `p494`; without it the 22 copies average **+0.003**.

---

# 4. Verdict: the slots left to 2026-12-14

12-09 is already spent (p531dp, p531dvt, p531dpt, p531xn, p531xe). That leaves **25 slots over 12-10 … 12-14**. Spend them like this.

**Worth a slot**

1. **A newer public notebook, copied verbatim, once it exists.** 14/14 fresh copies landed at or above −0.002, 13 of them above +0.002, and 17/23 copies overall reproduced the page to 0.000. This is the only positive-expectation bet in the entire history. Caveat that decides the rest of the plan: the public frontier *is* 0.531 and so are we, so this lever is **currently exhausted**. Check the public list once a day; if nothing scores > 0.531, do not spend a copy slot. If something hits 0.535, spend 2 slots on it immediately (one verbatim, one with the dataset attached — the `nn480-v2` failure mode shows a missing dataset costs everything).
2. **Rank-1 swap/lock mechanics on the current base, at most 2 slots.** Worst case −0.008, i.e. two molecules. This is the cheapest variance in the system: `p531c30` already tied at 0.531, `p531pos` cost −0.004, and `p531cf` (confidence-ordered swap cap) is the one remaining mechanic of this kind.

**Worth one slot, no more**

3. **The deep-rescoring family** — but note it has already failed once on the board: `p531dp` = **0.518** (−0.013), where the offline price was +0.067 and break-even was 32% rescue. `p531dpt` (outsiders at ranks 23-25, free coverage) and `p531dvt` (deep on the VT tier) are the two variants that could still be free rather than costly. If `p531dpt` ties at 0.531 it is a keeper — it adds coverage at zero risk; if it loses, close the whole route.
4. **A stage-off probe on whatever the next base is**, 1 slot. 22% win rate is the best of any arm type and it produced our largest arm gain, but 5/9 lost. It is a probe, not a program.

**Dead — do not spend a slot**

* **New candidate source.** 3/80, mean −0.010, 52 losses, worst −0.067. Includes every library, retrain, overlay and score channel we own.
* **Popularity / NP-likeness / family prior.** 1/32 and the cleanest board refutation we have (`p524pop` −0.064).
* **Fusion weight / lambda sweeps.** 5/58 with 25 losses, and every win was under +0.007 and destroyed by the next base change.
* **Tail insert and rank 2-5 insert.** 0 wins in 12 attempts, and ranks 2-5 are the region that pays: `HANDOFF` measured them at +0.037, so any insert there is a pure cost. If coverage is ever revisited it must splice **after rank 5**.
* **Multi-knob stacks ("other").** 3/47, mean −0.004, nothing attributable, nothing transferable.

**The uncomfortable number:** with 25 slots and a 6.3% arm win rate with a +0.009 ceiling, a pure-arm strategy expects **1.6 wins of ≤ +0.009 and a mean of −0.007**. The only way to beat 0.531 from here is a change that is not a knob — and the one such idea we sized (deep recall) has been tested once on the board and lost 0.013. That is the finding this history actually supports.

---

# Appendix: the eight submissions not in the table

| ref | date | status | note |
|---|---|---|---|
| 59619023 | 12-09 20:44 | PENDING | p531xn — p531s with `ENABLE_NPX` off (ablation) |
| 59619017 | 12-09 20:44 | PENDING | p531xe — p531s with `ENABLE_E180X` off (ablation) |
| 59613604 | 12-09 17:51 | PENDING | p531dvt — deep rescoring on the VT tier, outsiders at 2/4/6 |
| 59613584 | 12-09 17:50 | PENDING | p531dpt — deep outsiders only at ranks 23-25 |
| 58169903 | 11-09 16:33 | ERROR | nn480 rrk (whole-order LGBM isomer reranker), never scored |
| 58265549 | 11-12 07:41 | COMPLETE, no score | oz500plus-adduct-3tier-rr8, scoring returned blank |
| 57365991 | 10-18 19:06 | COMPLETE, no score | blank description; two submissions in the same second, most likely a helper double-submit |
| 57365985 | 10-18 19:06 | COMPLETE, no score | blank description; the pair-mate of 57365991 |

The four PENDING rows are the live 12-09 slate; if any lands above 0.531 the type table should be re-cut with it. The three blank-score COMPLETE rows were excluded from win/loss counts because they have no board reading.

---

*Rows: `work/r12_history.csv` (200 scored submissions, one per line, with base, single change, type, page score, delta). External arms: `work/r12_history_ext.csv`. Build and statistics: `work/r12/rows.py`, `build.py`, `ext2.py`, `final.py`, `copyfid.py`.*
