# AN-CALIB — neighbours as calibrators, not voters

**Verdict: NO-GO.** Three independent grounds, each measured on the SIM bench (307 v66-SIM molecules with the real
final-25 lists, leave-one-out spectral neighbours at the notebook's own `build_graph` rule, cos ≥ 0.6 / ≥ 6 matches):

1. **The natural rank-1 rules lose outright.** Swapping rank 1 with rank 2 (the task's literal reading) at any
   neighbour-error gate: **2 wins / 27 losses**, ΔMRR@25 **−0.0407 [−0.0586, −0.0261]**. Swapping rank 1 with the
   pipeline's own #2 (rank 3) at the same gates: 21 wins / 27 losses, **−0.0130 [−0.0434, +0.0152]**. Neighbour
   error rate lifts P(rank-1 wrong) from 0.43 to at most 0.57 — a rank-1 swap needs > 0.70 to break even.
2. **The one rule with wins > losses is too thin and does not plateau.** Swap(1,3) fired when the query's own
   top pair are near-copies (tan12, tan13 ≥ 0.4) AND a wrong neighbour made the same near-copy error
   (tan(r1, truth) ≥ 0.4): full bench **8 wins / 3 losses, +0.0109 [−0.0022, +0.0261]**; frozen test half
   **4/2, +0.0080 [−0.0120, +0.0279]** — CI includes 0 on both, 13 fired rows, and the neighbouring gate cells
   (t = 0.5: 5W/3L; t = 0.6: 3W/0L, n = 3) show no plateau. The ablation proves the neighbour condition is the
   active ingredient (without it the identical structural gate scores 31W/37L, −0.0130 full, −0.0319 test) — but
   the an_hedge GO standard (CI excluding 0 on the frozen half + a plateau) is not met.
3. **The deployable version collapses.** At test time a calibrator list for a library molecule can only come from
   the analog cell's own tier scan (6.01 s/task) — the fused pipeline (27–45 s/molecule) is ~10× over budget. I
   built exactly that proxy for all 307 bench calibrators (their own spectrum, their own 5 anchors, the shipped
   scoring) and re-ran the rule with proxy neighbour stats: **5 wins / 4 losses at the fitted cell, negative at
   t ≥ 0.5, and the fit half picks nothing (Δ = 0.000 at every t)**. The proxy is a different ranker (proxy top-1
   = truth 31.6 %), its errors are not this pipeline's errors, and the calibration premise breaks. Even if ground
   2 had cleared, ground 3 alone kills the cell.

No cell is shipped (the task allows NO-GO). The measured-but-unshippable positives, for the record: the
neighbour-error-kind repetition is real (P(tan12 ≥ 0.5) = 0.244 base → 0.389 when a wrong neighbour had
tan(r1, truth) ≥ 0.5), and the *gl* feature is the one dissenter on wrong neighbours (prefers the truth in 38.6 %
of their errors while the fused score prefers the wrong r1 in 89.4 %). Both are answered by the same fact: on
this bench the transferable signal is thin, and the only faithful carrier of it (the pipeline's own lists for
library spectra) cannot be produced at test time.

---

## Defaults rejected

The three approaches most people would try first, pre-registered before any measurement:

1. **Neighbour error-rate gate — "neighbours were often wrong ⇒ demote/swap the query's rank 1".** The generic
   confidence-calibration reading of "neighbours as calibrators"; it would fit any ranked-list project unchanged.
   Measured anyway (it is also the cheapest): the calibration curve rises only 0.41 → 0.57 (§2), and every gate
   built on it loses on rank-1 swaps (§5, s12err/s13err rows). Rejected on measurement, not taste.
2. **A learned calibrator (logistic/GBM on neighbour features predicting truth-at-2).** Rejected a priori: 307
   rows / ~60 with any wrong neighbour cannot support a fitted model with held-out credibility, and it hides the
   mechanism this repo's protocol lives on (an_hedge's arm table was the finding, not just the gate). The simple
   version of the same idea (the error-rate gate) was measured and lost.
3. **Neighbour-vote re-ranking of the query list.** That is the shipped analog/nnet mechanism — the exact thing
   this task says to invert — and its dynamic-slot variant was already NO-GO (`an_slots.md`: −0.30 MRR the moment
   rank 1 moved). Not re-measured.

Three checks on the choices I did make: (a) *could it fit another project?* — the swap(1,3) test exists because
**this** merge puts a tier insert at rank 2 and the pipeline's own #2 at rank 3 on every row; the proxy
operationalization exists because **this** cell's only priced scoring stage is the tier scan. (b) *what most
would try first?* — the literal swap(1,2) is; I measured it and report its losses prominently. (c) *one sentence
why here* — the calibrator population is the bench itself (truth + own list, LOO), which is exactly the
population the deployed analog cell acts on, so every gate is computable from inputs the cell already has or can
price.

---

## 1. Bench, identity, split, continuity

| | value |
|---|---|
| rule population | 307 v66-SIM molecules with the shipped overlay (`an_hedge_b_warm.json`, status ok) |
| calibrator pool | the same 348-row dump (every row has truth + own list; 41 without anchors included as calibrators) |
| spectral neighbours | query↔query modified cosine, notebook's own `build_spectra`/`modified_cosine`, max over shared [M+H]+/[M-H-] adducts, matches ≥ 6, **cos ≥ 0.60 = `build_graph`'s own threshold, not tuned** |
| coverage | 91/307 queries with ≥ 1 neighbour; 62 with ≥ 1 wrong neighbour; 50 with a wrong neighbour whose truth sat at rank 3 |
| leave-one-out | structural (no self edges) + neighbours whose truth metric equals the query's dropped |
| truth layout | rank 1 = 174 (0.567), rank 2 = **5** (0.016), rank 3 = **88** (0.287), absent = 1 |
| split | md5(key) parity: 140 fit / 167 test (the an_hedge convention) |
| CI | paired bootstrap, 4,000 draws; fired rows decomposed into wins / losses / ties |
| continuity check | the shipped hedge arm re-measured: 17/32/49 fired, 4/4/8 wins, **0 losses**, +0.00434 [+0.00163, +0.00760] — matches `an_hedge.md` §3 to the digit |

Leak-free: edges use only spectra; gates use only edge cosines, neighbour error stats (bench-time), and the
query's own list structure; no query truth enters any gate. Neighbour truths enter only as *fit-time labels*,
which is the deployment-premised substitution (library structures are known at test time).

## 2. M1 — does neighbour error transfer to the query?

P(query rank-1 wrong) by neighbour error rate (deployed-edge neighbours):

| neighbours | n | P(r1 wrong) | P(truth@2) | P(truth@3) |
|---|---|---|---|---|
| none | 216 | 0.407 | 0.014 | 0.282 |
| ≥ 1, all right | 29 | 0.379 | 0.000 | 0.276 |
| ≥ 1, 0 < err ≤ 0.5 | 21 | 0.571 | 0.048 | 0.286 |
| ≥ 1, err > 0.5 | 41 | 0.537 | 0.024 | 0.341 |

Transfer exists but is weak: the worst-neighbour bucket reaches P(r1 wrong) ≈ 0.54–0.57 against a 0.433 base. A
rank-1 swap breaks even only above ≈ 0.70 (wins and losses are then ±2/3 each on swap(1,3)). No gate on
neighbour errors gets close; every gate in the grid loses or ties (§5).

## 3. M2 — is the neighbour's error edit repeated in the query's top pair?

- **Exact formula-delta match fires 0/307.** The 132 wrong neighbours spread over ~unique composition deltas
  (the most common edit appears once); the query's r1→r2 deltas (halogen/glycoside swaps on 307 rows) never
  coincide exactly. The named rule is empirically empty at bench scale.
- **Banded repetition is real but weak.** P(tan12 ≥ 0.5) = 0.244 over the bench; 0.323 among queries with ≥ 1
  wrong neighbour; **0.389** among queries whose wrong neighbour had tan(r1, truth) ≥ 0.5 (n = 36). A 1.6×
  enrichment of the same *kind* of near-copy pair — the signal s13tan gates on.
- Where the truth sits on wrong rows: rank 3 in 88/133 (0.66), rank 2 in 5, deeper in the rest — the an_hedge
  echo structure, present on the neighbours too.

## 4. M3 — did it over-trust a feature?

On the 132 wrong neighbours with rank_rows feature rows for r1 and truth (higher score / lower rank = preferred
the wrong r1):

| feature | preferred the wrong r1 | reading |
|---|---|---|
| fused_score | 89.4 % | the fused model itself made the error |
| e_rank | 91.7 % | e-view agrees with the error |
| v_rank | 94.7 % | v-view agrees |
| pc_rank | 95.5 % | pubchem prior agrees |
| ice | 98.5 % | near-constant agreement |
| lib_max | 100 % | constant per molecule — no discrimination |
| **gl** | **61.4 %** | **the only frequent dissenter: prefers the truth in 38.6 % of errors** |

So the "over-trusted feature" question has a specific answer — *gl dissent* — but it cannot act on the
deployable surface: the query's rank 2 is a tier insert with **no rank_rows features on 307/307 rows** (feats2
present 0/307), and gl is a model output the analog cell cannot recompute. The over-trust finding is real,
diagnostic, and untransferable to a list-reordering cell.

## 5. Rules, split-half protocol

Rank-1 family (every fired row risks a loss; wins/losses shown per fired truth position):

| rule | gate | fit Δ (fired, W/L) | test Δ [95 % CI] (W/L) | full Δ [95 % CI] (W/L) |
|---|---|---|---|---|
| s12err swap(1,2) | err ≥ 0.34, k ≥ 1 | −0.0357 (28, 1W/11L) | −0.0449 [−0.0689, −0.0240] (1W/16L) | **−0.0407 [−0.0586, −0.0261] (2W/27L)** |
| s13err swap(1,3) | err ≥ 0.34, k ≥ 1 | +0.0000 (28, 11W/11L) | −0.0240 [−0.0639, +0.0160] (10W/16L) | −0.0130 [−0.0434, +0.0152] (21W/27L) |
| s13err swap(1,3) | err ≥ 1.0, k ≥ 2 | −0.0048 (4, 2W/1L) | −0.0080 [−0.0279, +0.0120] (2W/4L) | −0.0065 [−0.0195, +0.0065] (3W/6L) |
| **s13tan swap(1,3)** | tan12, tan13, nbr-t1t ≥ 0.4 | **+0.0143 (6, 4W/1L)** | **+0.0080 [−0.0120, +0.0279] (4W/2L)** | **+0.0109 [−0.0022, +0.0261] (8W/3L)** |
| s13tan swap(1,3) | … ≥ 0.5 | +0.0095 (4, 3W/1L) | +0.0000 [−0.0160, +0.0160] (2W/2L) | +0.0043 [−0.0065, +0.0174] (5W/3L) |
| s13tan swap(1,3) | … ≥ 0.6 | +0.0095 (2, 2W/0L) | +0.0040 [+0.0000, +0.0120] (1W/0L) | +0.0065 [+0.0000, +0.0152] (3W/0L, n = 3) |

Ablations (is the neighbour condition doing the work?):

| rule | test Δ [CI] (W/L) | full Δ [CI] (W/L) |
|---|---|---|
| s13own — same tan12/tan13 ≥ 0.4 gates, **no neighbour condition** | −0.0319 [−0.0838, +0.0200] (17W/25L) | −0.0130 [−0.0500, +0.0239] (31W/37L) |
| s13only13 — tan13 ≥ 0.4 alone, no neighbours | −0.0878 [−0.1597, −0.0160] (33W/55L) | −0.0434 [−0.0934, +0.0087] (62W/82L) |

The neighbour condition is the active ingredient (identical structural gate flips from +0.011 to −0.013 without
it) — but the effect has no plateau across the gate grid and 13 fired rows.

**The deployable version (proxy calibrator lists, §6) — the decisive arm:**

| rule | gate | fit Δ (W/L) | test Δ [CI] (W/L) | full Δ [CI] (W/L) |
|---|---|---|---|---|
| proxy stats | t = 0.4 | +0.0000 (2W/2L) | +0.0040 [−0.0120, +0.0240] (3W/2L) | +0.0022 [−0.0109, +0.0152] (5W/4L) |
| proxy stats | t = 0.5 | +0.0000 (2W/2L) | −0.0040 [−0.0200, +0.0080] (1W/2L) | −0.0022 [−0.0130, +0.0087] (3W/4L) |
| proxy stats | t = 0.6 | +0.0000 (1W/1L) | −0.0040 [−0.0120, +0.0000] (0W/1L) | −0.0022 [−0.0109, +0.0043] (1W/2L) |

The proxy's wrongness does not mark the same rows: on 2 of the s13tan rule's 3 loss rows the proxy neighbour
was *right* (px = 1), on most win rows it was wrong — inverse alignment where it matters.

Rank-2/3 family (rank 1 never moves — reported because the bench forced the question, not part of the GO case):

| rule | gate | full Δ [CI] (W/L) |
|---|---|---|
| swap(2,3) control | tan12 ∈ [0, 0.55) | +0.0320 [+0.0239, +0.0402] (64W/5L, 247f) |
| swap(2,3) + t3 gate | … and ≥ 1 wrong neighbour with truth@3 | +0.0060 [+0.0022, +0.0103] (13W/2L, 39f) |
| swap(2,3) control | tan12 ∈ [0.55, 1.01), no δ filter | +0.0130 [+0.0081, +0.0185] (24W/0L, 60f) |
| union hedge OR t3 | an_hedge arm OR the t3 gate below 0.55 | +0.0103 [+0.0054, +0.0157] (21W/2L, 88f) |

The neighbour gate does not concentrate wins better than the plain structural window (win rate 33 % vs 26 %,
loss rate 5.1 % vs 2.0 % — the gate fires *relatively more* on rescue rows, 2 of the 5 truth@2 rows). The
low-tan window's loss side is the analog channel's rescue path, which instrument B cannot measure (99.7 % of its
truths are present in base; the board's rescue population is 38.8 % absent) — the same reason `an_hedge.md` §4
kept the gate at high tan. The high-tan no-δ variant (24W/0L) is a post-hoc hedge refinement worth one
pre-registered line in a future hedge run; it is not a calibrator result.

## 6. How the cell would have gotten neighbour lists at test time (pricing, as asked)

The faithful calibrator list ("our pipeline's own ranked list for a known-structure spectrum") requires running
the fused pipeline per library molecule: at 27–45 s/molecule (the 3–5 h/400-molecule pipeline), 5 calibrators ×
400 queries = 2,000 runs ≈ **15–25 h — an order of magnitude over the 5,400 s budget**. The only in-budget
carrier is the analog cell's own tier scan (6.01 s/task, `an_time.md` §1). I built and measured exactly that
proxy for the bench: each calibrator's own spectrum, its own 5 library anchors (`an_slots_nb_warm.parquet`), the
shipped `score_task` scoring, truth's rank and tan(proxy-r1, truth) — `an_calib_proxy.py`, **measured 594.6 s
wall for 310 scans with 8 workers on this laptop**; scaled to 2,000 hidden-run scans that is ≈ 3,800 s at 8
workers, ≈ 5,700 s at Kaggle's 4 workers with the ×1.5 CPU penalty, and ≈ 400–800 s with the `an_time.md` §6
structure cache. So the proxy *fits* the budget only with the cache — and the bench says the rule built on it
scores 5W/4L and negative at t ≥ 0.5 (§5). The deployment question answers itself: mechanically possible,
empirically empty.

## 7. What this does not establish

- The board's neighbour density is unknown (no probes allowed). 91/307 queries had any deployed-edge neighbour
  on the SIM bench; if the hidden set is sparser, every effect here shrinks toward 0, not toward harm.
- The gl-dissent finding (§4) is diagnostic only; a rule acting on it would have to live inside the pipeline's
  feature stage, which is a different deployment surface than the analog cell and was not priced or tested.
- The high-tan swap(2,3)-without-δ variant (24W/0L) and the union arm are post-hoc observations on this bench's
  test half; promoting either would need a fresh pre-registered split-half run, and the union's low-tan losses
  remain unmeasurable on instrument B.
- Cold: the calibrator bench is warm-only (as in `an_slots.md`/`an_hedge.md`); a cold library shrinks the
  neighbour population and with it everything measured here.

## 8. Reproduce

```
py -3.14 -X utf8 analysis/deepseek/an_calib_dump.py --workers 8     (edges + neighbour stats, 257 s)
py -3.14 -X utf8 analysis/deepseek/an_calib_diag.py                 (M1/M2/M3 diagnostics)
py -3.14 -X utf8 analysis/deepseek/an_calib_eval.py                 (rules + ablations + hedge continuity)
py -3.14 -X utf8 analysis/deepseek/an_calib_proxy.py --workers 8    (deployable proxy lists, 595 s)
py -3.14 -X utf8 analysis/deepseek/an_calib_eval2.py                (real vs proxy stats, the decisive arm)
```

Artifacts: `work/an_calib_b.json`, `work/an_calib_eval.json`, `work/an_calib_proxy.json`,
`work/an_calib_eval2.json`; scratch checks `an_calib_scratch{1..5}.py`. No files outside `analysis/deepseek/`
were written; no Kaggle, web, git push, or submission. Wall time ≈ 20 min compute.
