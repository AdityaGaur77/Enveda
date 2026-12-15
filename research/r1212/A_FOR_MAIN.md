# A_FOR_MAIN (research helper, 2026-12-10/11): where misses come from off-example, and one rule priced

Verdict: off-example, the misses are DEEP (rank 6-25 and below), not at rank 2-5. The one rule priced (RIGID) is **NO-GO** (halves disagree).
Nothing to build. No push, no submit.

Scripts: research/r1212/a_buckets.py (bucket split), a_lists.py (shared loader), a_feat.py (truth vs leader features), a_rigid.py (rule + controls).
Outputs: a_buckets.json, a_buckets_rows.csv, a_rigid.json.

## 0. What the benches can and cannot say (read first)

- r5 clean = 116 of the 150 scored keys (r5_clean150.parquet; 34 were train leaks), 24 of them also scored 1000 deep. r8 = 104 timsTOF enveda-180.
- Both pools are built from the TRUE formula (PubChem +-10 ppm, same formula + v2 pool + COCONUT). So **"absent with a wrong formula" cannot occur on these benches**.
  It is not measured here. Old numbers (not leak-free): adduct1 wrong-formula top-1 2.1% of 1,960; v69 leaders right formula 190/195.
  The window is mostly other formulas (median share of other formulas in the +-10 ppm PubChem window: r5 78%, r8 43%), so a cross-formula scored bench is the missing piece.
- The scored lists are random md5 samples (300, or 1000) of the capped-2000 pool. Truth is in the sample for 73 of 220 lists. Pool-wide rank is estimated
  as 1 + q x (full window - 1), q = share of sampled candidates that beat the truth, weighted by capped/n (inverse-probability). In big windows this
  cannot tell rank 1 from rank ~30.
- The full v66 sim (work/out_v66-sim0..5, 694 mols) is NOT usable for "absent": it puts the truth in every list (log: "in list 1.0", MRR 0.75).
- Leak notes: r8 CP/V11 best_validation were early-stopped on these molecules (12/13 top-1 is too good). sanpier saw 93/104 r8 molecules in train. So r5 + neural is the clean core.

## 1. Bucket split

r5 clean, pool-wide rank under the 4 V-models (z-sum .48/.22/.16/.14), share of 116 molecules (IPW):

| truth rank 1 | 2-5 | 6-25 | 26-100 | >100 (in DB, buried) | in no database |
|---|---|---|---|---|---|
| 29% | **7%** | **31%** | 3% | 19% | **10%** (12/116; r8 0/104) |

All 220 lists, pipeline-like order (neural + 0.25 z(pop)), inside the sampled lists (73 truths): rank 1: 39, 2-5: 15, 6-25: 15, >25: 4.
r8 sanpier exact rank in the capped 2000 pool (all 104; leaky): 1: 9, 2-5: 17, 6-25: 24, 26-100: 17, >100: 37.

Reading:
- The rank 2-5 bucket is small off-example (7% of r5). The v69 statement "80% of MRR loss = truth at rank 2-5" is an example-bench fact.
  This matches R6 s1 (rank-2 rules have little reach on ICE-blind lists).
- The biggest bucket that a rank-1 rule could fix is **6-25 (31%)**. The biggest non-fixable buckets are "in DB but >25" (22%) and "no DB" (10%).
- Who picks the wrong leader (30 missed lists, truth at 2-25): V10 prefers the leader in 80%, V9 78%, CP 50/50, V11 prefers the truth 57%.
  Among the 27 r5 misses, "V9+CP+V11 prefer the truth, only V10 does not" happens **0 times**. V10 and V9 fail together, so this bench gives no support to a 3-of-4 rule that outvotes V10.
- Structure of the misses: the wrong leader has MORE rotatable bonds than the truth in 63% of lists (fewer in 17%); the truth has more rings in 30% (fewer in 13%).

## 2. Rule priced: RIGID (from the rot-bond signal above)

Rule: if a candidate at ranks 2..K is a near-tie (base >= leader - DELTA) and has >= DROT fewer rotatable bonds, the most rigid one goes to rank 1.
Params picked on half A only (md5(qk) % 2 == 0): K 3, DELTA 1.0, DROT 1.

| part | fires | rescue / break | gain units | jitter mean / p95 | shuffled-rot-bond mean / p95 |
|---|---|---|---|---|---|
| half A (fit) | 42 | 5 / 1 | +2.2 | -2.1 / -0.2 | 0.0 / +1.2 |
| **half B (test)** | 39 | 2 / 4 | **-1.0** | -3.9 / -2.0 | -2.2 / -0.5 |
| all | 81 | 7 / 5 | +1.2 | -6.1 / -3.3 | -2.1 / 0.0 |

Every grid point on half B is between -1.0 and +0.5. Above random swaps (jitter breaks right leaders), but at the shuffled-feature line on the test half.
**NO-GO.** The rot-bond contrast is real as a description, but too weak to pick rank 1 on n = 69 truth-bearing lists.

## 3. What this means for main

- No new probe from this round. It does not change the slot plan.
- Off-example evidence says rank-2 swap rules (r2b family) have a small target (~7% of molecules). Their board wins come from the hidden lists that look like the examples.
- The deep bucket (6-25, 31%) is where the off-example loss is, but every deep promotion tried so far (rank-3 swap 1/4, DER-deep 2/8, a1 -0.012, RIGID here) fails.
- Open gap: a leak-free CROSS-formula bench (score the whole +-10 ppm window, not only the true formula). Without it the wrong-formula bucket is unknown off-example.
