# R10_IDEAS — second formula, non-tier structure sources, and a pre-deep screen

Five ideas, each carried through a cheap offline kill test with a random-jitter control.
Three die, one is worth ~0.0015 MRR and costs ~3 % of rows, one is a free diagnostic that
has no consumer. All numbers below were produced by the scripts named next to them, in this
directory, single process (the two-worker cap was never binding). Nothing was pushed to Kaggle;
nothing outside `analysis/deepseek/` was written.

Pricing basis, from `r8_slots.md` / `budget.md`: rank-1 .490, ranks 2–5 .0846 (mean RR .437),
6–25 .0331 (.121), absent .392, MRR check .528. And the fact that now dominates this report:
the submitted `p531dp` deep stage is worth **+0.043 honest MRR** (R10_FULL) — so any add-on to
it has to fight for a slice of 0.043, not of the whole board.

## Defaults rejected

Three approaches that look obvious and were thrown out before any idea was written:

1. **Rank the ±10 ppm window by |ppm| and report the truth formula's rank.** Rejected: the R5
   asset builds its window around the *theoretical* mass of the truth formula, so the truth sits
   at 0.0 ppm by construction. The first run (`r10i_testa2.py`) returned a perfect 100 % top-1 and
   a 100 % top-2 — a tautology with a null control that also read 100 %. The scoring had to drop
   to the one score that does not touch the truth's mass: **how many tier structures carry that
   formula**. That is the only arm in this report that means anything for "second formula".
2. **Measure everything on `bench_hard` (2,932 molecules) because it is the big clean bench.**
   Rejected on two counts. `an_xaudit` showed 2,932/2,932 of those truths are train structures the
   ranker memorised, and `bench_hard_mols.parquet` contains **zero** molecules whose truth is
   outside the window (`truth_win_rank` max 466 ≤ `n_window` in all 2,932 rows). An absent-detector
   — focus (c) of the task — has no positive class there at all. `bench_hard` is used here only for
   formula-level claims, which are physical (mass error, formula counts) and not ranker recall.
3. **Fit a screen on the 245 leader-formula-wrong molecules and crown the best threshold.**
   Rejected: 245 events, and a threshold swept on them is selection noise exactly the way `an_gate.md`
   describes. Instead every screen below is reported as a threshold-free AUC on an **md5-parity test
   half frozen before the AUC was computed**, with a 200-draw **label-permutation** null on that same
   half. No model is fitted anywhere in this report; the one 4-feature logistic attempted
   (`r10i_testc.py`) diverged and was dropped rather than tuned.

A fourth default, cheap and tempting: **count COCONUT/LOTUS rows to argue they add nothing**
(they are 0.09 % of the window). Rejected — row share is irrelevant; the only number that matters
is how often a non-tier source supplies a truth the tier cannot, which is measured in idea 2.

## What these assets can and cannot measure

`r10i_testb.py`, absent census:
- `bench_hard`: 2,932 molecules, 0 with the truth outside the window.
- `r5_queries2_all`: 200 queries, **23** with `truth_in = False`.

So a "which list holds an absent truth" detector has 23 usable negatives and 0 labelled positives
in the right sense, against a board absent share of .392. Focus (c) is *unmeasurable with the
current assets*; idea 4 below is therefore a proxy (truth beyond our 25 slots), and it is labelled
as such rather than dressed up as an absent detector.

## Idea 1 — second formula from the window's formula population → **KILL**

**Mechanism.** When the list leader's formula is wrong, the deployed deep stage searches a
same-formula pool that cannot contain the truth, so it fails open and burns a sanpier-500 / CP-500
budget for nothing. If the ±10 ppm window's formulas are ranked by how many tier structures carry
each one, the pool can be rebuilt for formula #1 and formula #2 instead of only the leader's
formula, doubling the chance the searchable formula is the true one. The precursor mass never has
to be trusted beyond the window tolerance, so this is a pure structural prior.

**Evidence.** `r10i_testa2.py`, from `pc_mass.npy` (105,875,489 rows, sorted). Per query, a ±10 ppm
slice has **6,232 rows median (p90 16,639, max 42,858)** and **40 distinct formulas median**. Given
only the formula population, the truth formula is top-1 in **42.6 %**, top-2 55.4 %, top-3 62.6 %,
top-5 73.3 %, top-10 86.2 % of 195 windows. Uniform-order null: 7.94 % top-1 / 14.26 % top-2,
z = 20.6 over 200 draws. The prior is real and much stronger than chance — but it is far weaker
than the thing it would replace: the list leader's formula is already correct on **91.64 %** of
`bench_hard` (245/2,932 wrong; `r10i_bench.py`). The measure that would matter is the *within-list*
ballot, where mass-ordering gives 80.5 % top-1 / 89.4 % top-2 against count-ordering 73.5 % / 84.7 %
(random 49.4 % / 68.6 %) — and even there, on the 245 leader-wrong lists, count-ordering recovers
the truth formula as #1 only 26.5 % of the time, mass-ordering 54.3 %.

**Kill test.** Priced on top of the submitted stage (`r10i_price.py`): deep value is realised only
where the searched formula is right, so the stranded value is 0.043 × 0.0836 = 0.0036 MRR, and the
window's top-3 formula coverage captures at most 62.6 % of it → **ceiling +0.0022 MRR**, before the
rescue loss (R5 fused top-25 recall 0.871). Cost is not free: the same-formula pool grows from
2,147 rows median to 3,582 for two formulas (**1.67×** CP/V11 work), and the extra candidates are
other-formula structures that dilute the sanpier-500 prefilter. Jitter control: the 200-draw
permutation null above is the control for the *prior*; the 0.0022 ceiling is arithmetic and has no
jitter to beat.

**Verdict.** Kill. A +0.002 ceiling for 1.67× deep compute on a stage already worth 0.043 is not a
ship. The useful residue is the measurement itself: **the window's formula population is a much
worse formula oracle (42.6 %) than our own list leader (91.6 %).** Do not rebuild the deep pool
around a window prior.

## Idea 2 — attach the v2 pool (LOTUS/COCONUT, `pool_meta.parquet`) to the deep pool → **WEAK GO, ship only if free**

**Mechanism.** The deployed `deep_cell.py` locates exactly four files — `pc_mass.npy`, `pc_off.npy`,
`pc_smiles.npy`, `pc_ik14.npy` (`_dp_paths`, line 50–59) — and builds its same-formula pool from the
PubChem tier only. `ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet` (710,701 rows, 36 MB,
columns `key, smiles, formula, mass, src`) is a second, mountable table whose formulas the tier
sometimes does not contain at all. Unioning its same-formula, ±5 ppm rows into the deep pool costs
almost nothing and makes the pool non-empty at formulas where the tier has a hole.

**Evidence.** `r10i_testc.py` and `r10i_probe12.py`. On the 194 R5 queries, the truth's source is
pubchem 170 / pool 6 / coconut 1: **7/194 = 3.6 %** of queries have a truth that the PubChem tier does
not supply. On the 104 timsTOF queries it is **5/104 = 4.8 %**. Non-tier rows are only 0.091 % of all
window rows, so a src-permuted null expects 0.17 (r5) and 0.09 (tims) such queries per draw;
observed 7 and 5 → **40× and 56× the null** (q95 = 1 in both cases). All 7 keys resolve in
`pool_meta`. For 2 of the 7 the tier has **zero** rows within 5 ppm (C6H10O3, C7H9N3 — small polar
fragments), i.e. the deep stage currently searches an empty pool and fails open; the other 5 have
248–11,139 tier rows at that mass but not that structure. Note what the 7 actually are:
C20H34AuO9PS and C34H36MgN6O6S2 — organometallic edge cases, not natural products.

**Kill test.** Ceiling = 0.043 × 0.036 = **+0.0015 MRR** (r5; +0.0021 if timsTOF's 4.8 % is used
instead), before the rescue loss and before the CP/V11 reliability on organometallics. Cost: 182
extra rows against a 6,232-row window, **+2.9 %**, and one extra 36 MB parquet read. Jitter control:
the 200-draw src-permutation null above — the arm beats it 40× / 56×, so the *coverage* claim is
solid even though the *value* is small.

**Verdict.** Weak go, and only because it is nearly free. +0.0015 sits below board granularity and
cannot be verified on a submission; it should ride along with a future deep-stage rebuild, not
justify one. Boundary: this changes what is in the pool, not where an outsider is inserted — slot
policy stays with R10_POLICY.

## Idea 3 — |precursor ppm| of the leader as a formula-confidence screen → **KEEP as a free guard, KILL as a gain**

**Mechanism.** `mass_ppm = (candidate mass − target_mass)/target_mass·1e6` against the *measured*
precursor (`build_bench.py` line 341), so a leader whose formula is wrong is systematically farther
from the measurement than one whose formula is right. That makes |ppm| a zero-cost confidence
signal on the formula the deep stage is about to spend its whole budget on — computed from two
numbers already in scope.

**Evidence.** `r10i_price.py`, `bench_hard`. P(leader formula wrong) = **8.36 %**. |ppm| of the
leader: p50 **5.81 / p90 8.96** when the formula is wrong, **0.43 / 2.93** when it is right.
AUC = **0.928**, label-shuffle null 0.499 ± 0.019, **z = 23.1** over 200 draws. Gate table on the
full bench: t = 2 ppm fires 26.7 % with precision 28.9 % / recall 92.2 %; t = 3 → 15.2 % / 43.4 % /
79.2 %; t = 4 → 9.8 % / 58.2 % / 68.2 %; t = 5 → 7.7 % / 63.7 % / 58.8 %. Shuffle-null precision
is 8.4 % at every threshold, so each row is 3.5–7.6× the null.

**Kill test.** The signal survives every control; its *consumers* do not. The only action it enables
is "search another formula", whose whole prize is idea 1's +0.0022 ceiling. A gate that only says
"this formula is doubtful" and cannot name a better one has no MRR to spend. Jitter control: the
200-draw label shuffle is the control and it is beaten at z = 23.1 — this is a genuine detector, not
a threshold artefact.

**Verdict.** Keep the computation, kill the ambition. Log `|ppm|` alongside the deep-stage auditor
(it is free and it is the best formula-quality diagnostic available), and treat the t ≈ 3 ppm / 43 %
precision point as the trigger for the organometallic / empty-pool fallback in idea 2. Do not build
a gain arm on it.

## Idea 4 — log(window size) as a pre-deep screen for "truth beyond our slots" → **KILL**

**Mechanism.** If the ±10 ppm window a list was drawn from is large, the 25 slots are a thinner
slice of it and the truth is more likely to be one of the rivals we never show. `log(1+n_window)` is
free at inference and, unlike any ranker score, is not something the ranker already conditions on.

**Evidence.** `r10i_testc2.py`, md5-parity split frozen at 1,491 fit / 1,441 test, target =
`truth_win_rank > 25` (base rate 7.6 %, n = 223). Test-half AUCs: **log_nwin 0.829** (null 0.501 ±
0.026, **z = 12.4**), leader formula share 0.718 (z = 8.3), leader |ppm| 0.558 (z = 2.0),
n_formulas-in-list 0.277 (inverted), **tani_leader 0.500 (z = 0.0)**, log n_spectra 0.422. Gate on
log_nwin, thresholds fixed on the fit half: q80 (t = 5.08) fires 21.9 % of lists at precision 21.8 %
/ recall 60.5 % (jitter precision 7.8 % ± 1.3); q90 (t = 5.43) fires 13.0 % at 24.1 % / 39.5 %.

**Kill test.** The screen works and is worthless, for two reasons that the measurement forces.
First, it predicts a state we already handle: the deep insert is fail-open and rank 1 is never
touched, so "truth beyond 25" costs partial credit, not MRR — the screen's only realisable action is
*skipping compute*. Second, the absents it would ideally catch are 23 in `r5_queries2_all` and 0 in
`bench_hard`, so the screen that matters cannot be fit at all. Jitter control: 200 label shuffles on
the same test half; the AUC is 0.829 against 0.501 ± 0.026, so the finding is real and the verdict is
not a power failure.

**Verdict.** Kill as an MRR idea. It is a compute governor at best, and compute is not the binding
constraint at 8.3 h with the stage already submitted. Its one useful by-product: **Tanimoto to the
leader carries nothing** — see idea 5.

## Idea 5 — Tanimoto(candidate, list leader) as a gate on deep winners → **KILL**

**Mechanism.** The deep scorer ranks by spectrum–structure agreement and knows nothing about how
close a candidate is to what the list already believes. Gating the inserted outsiders on their
fingerprint similarity to the list leader would filter deep picks that are structurally eccentric —
the cheapest possible sanity check on the CP/V11 outsider, one Morgan comparison per candidate.

**Evidence.** `r10i_bench.py`. Over the whole bench the signal looks alive: AUC(tani_leader, truth vs
rival) = 0.765 (np) and 0.813 (timsTOF), truth median 0.652/0.410 against rival median 0.156. That is
almost entirely an artefact of rank 1, where the truth *is* the leader and tani = 1 by construction
(verified: 100 % of rank-1 truths have tani_leader > 0.99). **Restricted to the miss population —
the 223 molecules with truth beyond rank 25, the only ones a gate could help — the AUC is 0.465**,
with truth-to-leader tani p25 0.127 / p50 0.173 / p75 0.319, indistinguishable from rivals.

**Kill test.** 0.465 is at or below the 0.500 null, and unlike idea 4 the null here needs no
simulation: a similarity gate is directionless exactly where it would be used. Note also that
`an_iso75` already showed same-formula constitutional isomers cannot be split at composition level;
this is the same wall seen through fingerprints. Jitter control vacuous by construction (AUC below
0.5 means no threshold to jitter); the honest statement is that the *overall* 0.765/0.813 is a
rank-1 artefact and must not be quoted as evidence of a gate.

**Verdict.** Kill. Do not add a similarity gate to the deep insert.

## Summary

| # | Idea | Test result | Jitter control | Ceiling | Verdict |
|---|---|---|---|---|---|
| 1 | second formula from window formula population | truth formula top-1 42.6 % (leader 91.6 %) | uniform order 7.94 %, z 20.6 | +0.0022 for 1.67× CP | **KILL** |
| 2 | attach `pool_meta.parquet` to the deep pool | tier misses the truth on 3.6 % / 4.8 % | src permutation 0.17/0.09 → 40×/56× | +0.0015 for +2.9 % rows | **weak GO (free-rider)** |
| 3 | \|precursor ppm\| formula-confidence screen | AUC 0.928 | label shuffle 0.499, z 23.1 | needs idea 1 to act | **KEEP as guard** |
| 4 | log(window size) pre-deep screen | AUC 0.829 | label shuffle 0.501, z 12.4 | compute only; 0 absents to fit | **KILL** |
| 5 | Tanimoto gate on deep winners | miss-pop AUC 0.465 | n/a (below null) | 0 | **KILL** |

The single transferable fact: **our own list is a better formula oracle than the ±10 ppm window**
(91.6 % vs 42.6 %), so every "second formula" design is buying a 0.002 slice of a 0.043 stage. The
tier's real hole is not formula ambiguity but **absent structures at organometallic formulas**, and
`pool_meta.parquet` is the 36 MB table that fills it for 3.6 % of lists at 3 % extra cost.

Scripts: `r10i_testa2.py`, `r10i_testb.py`, `r10i_testc.py`, `r10i_testc2.py`, `r10i_bench.py`,
`r10i_price.py`; artefacts `work/r10i_*.json`, `work/r10i_testa_win.parquet`.
