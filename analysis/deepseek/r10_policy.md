GO — the deep outsider insertion works end-to-end: ship it as built (slots 2/4/6, rank 1 kept); do not
add the beat-all gate and do not replace slots with the r8-preferred KEEP1 rerank.

## Defaults rejected

1. Score real pools for bench_npc. Rejected: hours of CPU; the 125 r5_scores_300 queries are clean
   holdouts with scored pools (leak-cleaned on the tautomer key).
2. Measure on the judge's real pipeline lists. Rejected: no CP/V11 scores there (new scoring, 119
   molecules); kept for the wrong-formula rate.
3. Rerun r8's policy model and call it the answer. Rejected: it never simulated acceptance against
   members, displacement or truncation, and its KEEP1 preference FLIPS end-to-end. (Also rejected:
   truth at its builder-natural rank — confounds builder strength with the strata; 2%-jitter as the
   only control — the deep signal survives it.)

## Test

Proxy 25-lists from the R5 queries (builder = e160 blind fusion, closest leak-free stand-in for the
0.531 stack), truth placed at the hidden mix .49/.085/.033/.39 by band pmfs, deep stage = exact
deep_cell math on the cached CP/V11 scores, dMRR per hidden molecule, cluster bootstrap 10k, md5
halves, board reach Q=.865. Protocol/tables: analysis/deepseek/r10_policy/r10_policy_details.md.

| arm | e2e board [95% CI] | fit/test | rescue given in-pool |
|---|---|---|---|
| slots 2/4/6 (shipped) | **+.0968** [+.0735,+.1191] | +.103/+.092 | .32 (29/38) |
| rank 2 only | +.0827 [+.0552,+.1095] | +.089/+.078 | .28 |
| ranks 3/5 | +.0697 [+.0534,+.0854] | +.071/+.069 | .22 |
| beat-all gate 2/4/6 | +.0594 [+.0338,+.0859] | +.060/+.059 | .18 |
| KEEP1 rerank 2-25 | +.0853 [+.0572,+.1130] | +.094/+.078 | .27 (deeper ranks) |

CONTROL: random-signal null (CP-100 + fused z randomized, same machinery, 120 draws, fit-selected)
med −.0017 / p90 +.0013 — every arm beats it ~50x. 2%-raw jitter: med +.0961 / p90 +.0975 — arms tie
it (stability; no tie-convexity channel exists — no ties in the deep z).

## Findings

- slots 2/4/6 is best end-to-end. KEEP1's r8 advantage flips: it demotes present truths at ranks 2-5
  (−.144; 3/38 evicted) and rescues at deeper union ranks (RR .27 vs .32); the model's aggregate loss
  term hid the rank-2 demotion. The beat-all gate fires on 8% of lists and gives up most of the rescue.
- Mechanism: CP-100 prefilter survival given in-pool = 38/38 — the funnel loss is all in the fused
  competition; the shipped policy always fills its 3 slots and rescues 76% of in-pool absent truths
  (21/29 at rank 2).
- Reach: proxy reach .304 (measured); break-even board reach Q = .104 — the gain survives any
  plausible haircut (Q .5 -> +.050). Depth-2000 pool: rescue .21, +.0587; the board pool (≤500) sits
  between the 300/2000 proxies. Weak sanpier builder: +.074. Uniform 6-25 band: +.0970.

## Wrong-formula case (task item 3)

0 in the R5-query proxy (pools same-formula-as-truth by construction) and 0/1001 on the bench
composite lists (also same-formula by construction). On the judge's REAL lists: 4.2% overall (0/49
rank-1, 4/63 at 2-5, 1/6 at 6-25). Cost under slots 2/4/6: extra present displacement −.0008,
unreachable absent rescue ≤ −.005 (absent-band rate unmeasured, bounded by the 4.2%) — a ≤6% haircut.

Caveats: builder is fusion-only (weak-member bound −20%); rescue-given-in-pool assumed transferable
to the board's sanpier-500 funnel (54% of windows exceed 500; retention unmeasured — reach .66-.91,
break-even .104 covers it); rescue measured on 38 queries; timsTOF transfer unconfirmed (r8_tims).
Artifacts: analysis/deepseek/r10_policy/.
