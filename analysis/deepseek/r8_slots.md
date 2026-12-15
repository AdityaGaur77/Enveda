GO

# R8_SLOTS — where deep-rescored outsiders fit without spending present truths

## Defaults rejected
1. **Swap rank 1 for the deep top pick.** Rejected: budget.md's histogram moves +.050 into rank1 at 0.531 (rank1 .490, absent .392); a swap pays 0.5 on 49% of molecules — 37% top-1 cannot pay it.
2. **Fill the tail (21-25), "cannot hurt rank 1".** Rejected: +.011, beats jitter by <2x; budget.md prices all of 6-25 at .004 MRR.
3. **Sweep the z-margin gate and ship the best.** Rejected: on 54 pools precision rises .37→1.00 as t goes 0→2, but fire falls .96→.06 and net .049→.009.

Checks: (a) not portable — the gain is this board's .392 zero-MRR bucket, not generic; (b) rank-1 swap is first, KEEP1 is not; (c) CP/V11 puts truth top-1 in 37% of same-formula pools (median 2.5) while our 25 misses 39% — the constraint is a slot, not a catalogue.

## Base rates and deep pmf
budget.md s1: rank1 .490, 2-5 .0846 (mean RR .437), 6-25 .0331 (.121), absent .392; MRR check .528. an_gold.md s2 splits 137 present-not-rank-1 as 71 r2 / 34 r3 / 18 r4-5 / 14 deeper. absent.md: truths in PubChem ±10 ppm 2389/2623, median rank 622 of ~14k; the old 5-slot channel was +.0048. Deep rank, z(cp)+z(v11) tie-averaged: r5_scores_300.pkl n=54 top1 .370 / top5 .704 / top25 .944 / MRR .513; r5_analysis_300_deep300.json n=22 .318/.636/.864, .480; r8_full.pkl depth-2000 (in progress) n=42 .321/.571/.881, .427. P(truth in pool) .865 (task .85-.88; r5_pool_stats2 177/200). Skipping library_max≥.825 removes mostly solved rank-1 rows, cancelling in gain and loss.

## Model
400 molecules, 1/r. Absent gain = .392·.865·P(deep rank j)/slot_j; present loss = truth pushed down per insertion above it, or evicted. Break-even κ scales the deep pmf; p* = κ·top1. CI = 2k bootstrap of the 54 bench molecules. Control: 300 draws, random ranks, λ grid {0,.05,.1,.2,.5,1}, fit on md5 half, plus ideas3's +.003 tie-convexity.

| policy | dMRR [95% CI] | depth2k | jitter med/p90 | κ | p* |
|---|---|---|---|---|---|
| rank2 | +.052 [.030,.072] | +.044 | .017/.023 | .17 | .065 |
| rank3+5 | +.047 [.034,.061] | +.037 | .013/.019 | .064 | .024 |
| rank2+4+6 | +.067 [.047,.087] | +.052 | .019/.026 | .15 | .055 |
| tail21-25 | +.011 [.009,.013] | +.009 | .005/.007 | .012 | .004 |
| rank2, gap>.5 | +.036 | — | .009/.012 | .12 | .046 |
| **KEEP1 ranks 2-25** | **+.095 [.073,.115]** | **+.073** | −.031 | .037 | **.014** |

All arms beat fit-selected jitter; gating cuts fire faster than precision.

## Best policy
KEEP1: re-order ranks 2-25 jointly with the deep pool, keep rank 1. Gain .099, loss .004; expected +.095 [+.073,+.115], partial depth-2000 pmf +.073; Q=.85–.88 moves it <.006. Break-even deep top-1 = 1.4% vs measured 32–37%. If 2-25 cannot be rescored: rank2+4+6 (+.067). Caveat: pmf is QTOF/Orbitrap holdouts at depth 300–2000, not timsTOF; R8_TIMS must confirm. If timsTOF top-1 falls below 1.4%, flip to NO-GO.

Reproduce: `analysis/deepseek/r8_slots_model.py` → `work/r8_slots_model.{json,txt}`.
