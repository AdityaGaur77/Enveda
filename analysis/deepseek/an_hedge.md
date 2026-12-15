# AN-HEDGE — swap rank 2 when rank 1 and rank 2 are near copies

**Verdict: GO, scoped.** On the SIM bench (307 v66-SIM molecules with their real final-25 lists), a
gate at **Tanimoto(rank1, rank2) ≥ 0.55** that **exchanges rank 2 with the first candidate in ranks
3-10 whose Tanimoto to rank 1 is < 0.5** (rank 1 never moves) scores

| half | fired | wins / losses / ties | ΔMRR@25 | 95 % paired CI |
|---|---|---|---|---|
| fit (n=140, gate chosen here) | 17 | 4 / 0 / 13 | +0.00476 | +0.0012 … +0.0095 |
| **test (n=167, frozen gate)** | 32 | **4 / 0 / 28** | **+0.00399** | **+0.0010 … +0.0080** |
| full (n=307) | 49 | 8 / 0 / 41 | +0.00434 | +0.0016 … +0.0076 |

The mechanism is not the one the task sheet guessed. P(rank-2 correct | rank-1 wrong) is **flat ≈ 0.04
at every Tanimoto level** — near-copies do not mark a wrong rank 1 (P(rank-1 correct) is also flat,
0.52-0.60 per bucket). What a near-copy rank 2 marks is a *redundant* rank 2: the analogue vote put an
echo of the pipeline's own top pick at rank 2 and demoted the pipeline's real #2 to rank 3. All 8 wins
are exactly that: truth at ship rank 3 (the pipeline's #2) restored to rank 2. **Zero losses in 49
fired rows** — on fired rows rank 2 was never the truth (0/49; 0/21 with rank 1 wrong) — and rows
whose truth is absent from the 25-list contribute exactly Δ=0 (a pure reorder cannot change their
score), so the board's 38.8 % absent population is untouched by construction.

On the task's named bench (an_cold/an_var analog bench, warm and cold) the hedge **cannot fire**:
Tanimoto(rank1, rank2) never reaches 0.5 in any of 200 lists (96/100 below 0.30 warm), so Δ = 0.000
[0.000, 0.000] on both halves of both scenarios. That bench's rank 1 is the raw tier model (2 % right)
and the analogue vote almost never echoes it; the near-copy configuration exists only where the base
list is strong enough for the vote to echo it — i.e. the SIM lists, which is also where the deployment
ships. Cold is not the risk here: the gate sits on base-vs-analogue agreement, and the analog bench
shows the rescue path (truth absent, analogue top-1 = truth) lives at *low* Tanimoto to the wrong base
pick — the gate never sits on it.

Board projection: ≈ **+0.0026 MRR@25** (+0.0043 × the 0.61 present-truth share; absent rows exactly 0),
assuming the 16 % firing rate transfers. That is ~3 % of the analogue channel's own +0.0937 — it rides
along on a re-submit, it is not a reason to re-submit. Cell: `an_hedge_cell.py` (drop-in replacement
for the shipped ANALOG cell; fail-closed guards byte-identical; validated 0/307 mismatches vs the
bench arm).

---

## Defaults rejected

The three approaches most people would try first, per the antialgorithm pre-registration:

1. **The positional promote — "best from ranks 3-10" read as "next in line", promote rank 3 to rank 2
   with a shift.** This is the literal reading and the default pick. Measured as `h2first`:
   **+0.0013 [−0.0020, +0.0049]** — the shift demotes base[2…] for nothing. The *exchange* (`h2swap`)
   is the version the data supports. Not used as the pick; kept as an arm.
2. **In-sample gate tuning — scan Tanimoto thresholds on the whole bench and report the best number
   (or eyeball τ = 0.85 "near-copy").** Rejected: every earlier gate in this repo that was tuned
   in-sample failed out-of-sample (`an_cold.md` §3 — the only zero-warm-cost gate was negative in
   expectation; `an_slots.md` §4 — every confidence slice negative). Used instead: gate chosen on the
   fit half only (md5-key parity, conservative tie-break toward firing less), applied frozen to the
   test half. The in-sample best ("oracle", (0.55, 0.6), +0.00651) is reported but **not shipped**.
3. **MMR / greedy max-min diversity re-ranking of the top-10.** Rejected: it re-orders by fingerprint
   geometry alone and discards the channel structure (pipeline pick vs analogue vote) that this merge
   is entirely built on; this repo already measured what channel-blind reorders cost (`an_slots.md`:
   −0.30 MRR the moment rank 1 moved). Kept only as a stable partition of ranks 2-5 (`g25`):
   +0.0031 [0.0000, +0.0065] — same direction, weaker than the exchange, not shipped.

Three checks on the choices I did make: (a) *could it fit another project?* — the exchange exists
because **this** merge puts the vote's echo at rank 2 and the pipeline's own #2 at rank 3; a merge
without that structure has no such arm. (b) *what most would try first?* — no, the positional promote
is; the exchange won on measurement. (c) *one sentence why here* — on fired rows rank 2 is an echo of
rank 1 while rank 3 is the pipeline's demoted #2, so swapping them restores the pipeline's own order
whenever the echo is redundant, and touches nothing otherwise.

---

## 1. Benches and baseline validation

| | instrument B (primary) | instrument A (the an_cold/an_var bench) |
|---|---|---|
| molecules | 307 v66-SIM molecules with the **real final-25 list** (`rank_rows.final_rank`) | 100 held-out timsTOF class-3 truths |
| base list | real pipeline list, rank-1 precision 0.567 (board: 0.440) | raw ±10 ppm tier order (rank-1 0.02) |
| analog path | the notebook's own (5 anchors, cos⁴, ±10 ppm tier) | deployed retrieval (`analog_var_neighbors_2ad.parquet`), cos⁴, k=5 |
| merge | shipped 5-slot at output ranks 2,4,6,8,10 | same |
| identity | frozen competition key (`f47` InChIKey-14) | bench ik14 (`analog.md` convention) |
| baseline check | shipped MRR@25 **0.69200** = `an_slots.md` §3 to 4 decimals; top-1 0.5668 | top-1 0.02, top-5 0.47, mrr5 **0.10667** = `an_var.md` `k5_246810_pow4` to 5 decimals |
| scenarios | warm | warm **and cold** (library minus `enveda-180`) |
| split (md5 parity) | 140 fit / 167 test | warm 47/42, cold 33/35 |

Cold A baseline: mrr5 0.04292, mrr25 0.1208 over the 68 queries with anchors. The arms operate only
where the overlay inserted ≥ 1 candidate (B: all 307; A warm: 89, A cold: 68) — the exact population a
deployed hedge inside the analog cell can act on.

Leak-free: identity excludes the query's own key under the competition metric key on B (the retrieval
already drops the truth's raw and tautomer keys; `an_cold.md` §2 verified 0 metric-identity collisions
in these neighbour lists); on A the bench identity is the ik14 the bench has always used. No truth
information enters any gate — the hedge reads only the submitted list.

## 2. The diagnostic: P(rank-2 correct | rank-1 wrong) vs Tanimoto(rank1, rank2)

Instrument B, shipped merged lists (rank 2 = the analogue top insert on all 307):

| Tanimoto(r1,r2) | n | P(r1 correct) | P(r2 correct \| r1 wrong) | P(truth in 2-5 \| r1 wrong) | mean copies of r1 in ranks 2-5 |
|---|---|---|---|---|---|
| 0.00-0.30 | 134 | 0.604 | 0.038 | 0.849 | 0.32 |
| 0.30-0.50 | 98 | 0.520 | 0.043 | 0.894 | 0.77 |
| 0.50-0.70 | 62 | 0.597 | 0.040 | 1.000 | 1.57 |
| 0.70-0.85 | 13 | 0.385 | 0.000 | 1.000 | 2.46 |
| ≥ 0.85 | 0 | — | — | — | — |

Readings:

- **The task's premise is half right.** Rank 2 *is* wasted — P(r2 correct | r1 wrong) ≈ 0.04 everywhere.
  But the waste is **not** Tanimoto-dependent, and near-copies do not mark a wrong rank 1: P(r1 correct)
  is flat (0.52-0.60) across buckets. "Wrong together" is not the mechanism.
- **What Tanimoto(r1,r2) actually marks is redundancy**: the number of rank-1 near-copies sitting in
  ranks 2-5 rises 0.32 → 2.46 with the bucket. High-tan rows are rows where the analogue vote echoed
  the base's pick (its canon twin was deduped away, leaving the echo's runner-up at rank 2).
- Max observed Tanimoto(r1,r2) = 0.727: true near-identical structures are already removed by the
  shipped canon-SMILES dedupe, so "near copies" here means scaffold echoes at 0.55-0.73.
- Instrument A, warm: 96/100 lists have tan(r1,r2) < 0.30, 4 in 0.30-0.50, **none ≥ 0.50**;
  P(r2 correct | r1 wrong) = 0.340 (n=94) in the low bucket. Cold: same shape (0.105, n=95). The
  analog bench's rank 1 (raw tier model, 2 % right) is almost never echoed by the vote — the
  configuration the hedge targets does not exist there, warm or cold.
- Ranks 2-5 as a group: P(truth in 2-5 | r1 wrong) is already 0.85-1.00 in the mid/high buckets — the
  group holds the truth fine; what it holds it *as*, on fired rows, is a demoted rank 3.

## 3. Arms and the split-half gate

Arms (rank 1 fixed everywhere; fired only when tan(r1,r2) ≥ τ; swap-in needs tan(c, r1) < δ):

| arm | rule |
|---|---|
| `h2first` | promote the first different candidate in ranks 3-10 to rank 2 (shift down) |
| `h2first3` | `h2first`, and the next different one to rank 3 as well |
| `h2swap` | exchange rank 2 with the first different candidate (no shift) |
| `h2analog` | promote the best *analogue-slot* candidate (ranks 4,6,8,10 = new[1..4]) that is different to rank 2 |
| `g25` | stable-reorder ranks 2-5: different-from-r1 first, near-copies last |

Grid τ ∈ {0.50…0.95} × δ ∈ {0.40, 0.50, 0.60} × 5 arms = 150 combinations, scored on the fit half by
MRR@25; ties break toward higher τ then lower δ (fire less). The fit half chose **`h2swap`,
τ=0.55, δ=0.50** (+0.00476, 17 fired, 4W/0L); applied frozen to the test half: **+0.00399
[+0.0010, +0.0080]** (32 fired, 4W/0L). Full bench at the fitted gate, per arm:

| arm | ΔMRR@25 | 95 % CI | fired |
|---|---|---|---|
| **h2swap** | **+0.00434** | **+0.00163 … +0.00760** | 49 |
| g25 | +0.00309 | 0.00000 … +0.00651 | 31 |
| h2first | +0.00130 | −0.00201 … +0.00489 | 49 |
| h2first3 | −0.00016 | −0.00404 … +0.00391 | 49 |
| h2analog | **−0.00375** | **−0.00581 … −0.00201** | 34 |

The arm ordering is itself the finding: promoting *deeper* candidates (`h2first3`) or the analogue
channel's own runner-up (`h2analog`) is neutral-to-harmful — on fired rows the analogue runner-up is
itself an echo of the same scaffold, so swapping one echo for another while demoting base[1] pays
**−0.0038**. The only arm that pays is the one that hands rank 2 back to the pipeline's own #2.

**Fired-row decomposition (h2swap, full bench):** 49 fired = **8 wins** (all ship rank 3 → arm rank 2,
+1/6 each; the swap-in is the pipeline's own #2 from rank 3 in every winner) + **41 exact ties** +
**0 losses**. Swap-in source: base rank 3 on 23/49 (all 8 winners), deeper base ranks on 14, an
analogue-slot candidate on 12 (all ties). 0/49 fired rows had rank 2 = truth; 0/21 with rank 1 wrong.
No fired row with a correct rank 1 moved the truth at all (no metric-twin rank 2 exists at τ ≥ 0.55).

**τ-profile (plateau check).** δ=0.50: CI excludes 0 for τ ∈ {0.40, 0.50, 0.55, 0.60}; δ=0.60: for
τ ∈ {0.40…0.70}; nothing fires at τ ≥ 0.75. The effect is a plateau across the plausible range, not a
spike at the fitted point. The in-sample best gate is (0.55, 0.60): full-bench CI [+0.0033, +0.0103],
12W/0L, 58 fired — **post-hoc**, reported as a sensitivity; selecting it now would burn the holdout,
so the shipped cell keeps the protocol pick (0.55, 0.50). The only loss observed anywhere in the grid
is 1 row (τ=0.50, δ=0.60, fit half).

Instrument A: **no arm fires at any gate in the grid** (tan < 0.5 everywhere), so every Δ is exactly
0.000 [0.000, 0.000] on both halves, warm and cold. The hedge is a no-op where the base is weak —
which is also why it cannot rescue the analog bench's real problem (its base rank 1 is wrong 98 % of
the time; that is `an_slots.md`'s finding, not this one).

## 4. Why the zero-loss structure should transfer (and where it might not)

- **Absent-truth rows are mathematically untouched.** The hedge reorders within the 25-list; membership
  is unchanged, so a truth outside the list scores 0 before and after. The board's 38.8 % absent
  population contributes exactly Δ=0 — the hedge cannot damage the analogue channel's rescue value,
  because a *rescued* truth is by definition in the list, i.e. in the measured population.
- **The rescue path is not on the gate.** The feared loss is: truth absent from base, analogue top-1 =
  truth at rank 2, rank 1 wrong, tan(r1, rescuer) ≥ τ → the swap demotes the rescue 0.5 → 0.333.
  Measured where that population exists (instrument A, 38 % absent truths): the rescuer is
  structurally different from the wrong base pick — tan never reaches 0.5, 0 fired rows, warm and cold.
  On B the same conditional (r2 = truth | r1 wrong, fired) is 0/21. The chemistry agrees with the
  arithmetic: an echo of the base's scaffold carries the base's error, and when the vote echoes the
  base, the base is usually right (`an_slots.md` §4 agreement slices: P(base rank-1) 0.59-0.83).
- **What could still break it on the board:** (i) the firing rate (16 % of with-anchor molecules on B)
  could be lower — the effect scales with it; (ii) P(truth at pipeline rank 2 | fired, rank 1 wrong)
  could be lower than B's 8/21 — B's truths are 99.7 % present in base, the board's 61 %, so the
  per-present-row gain should be read as an upper bound; (iii) the 0/21 loss rate has a rule-of-three
  95 % upper bound near 14 %, which would nearly cancel the measured +0.027 per fired row if it
  transferred in full. The honest size estimate is the SIM-measured +0.0043 × 0.61 ≈ **+0.0026**
  board-wide, with the caveat that its downside is bounded near 0 by the absent-rows-equal-0 proof
  plus the measured 0-loss structure, not by a board measurement.
- The hedge is ~3 % of the analogue channel's own board value (+0.0937). Like `an_var.md`'s linear-cos
  note: it rides along on a re-submit made for another reason; it is not a reason to re-submit.

## 5. Deployment

`analysis/deepseek/an_hedge_cell.py` — the shipped ANALOG cell with exactly three additions:
`_HEDGE_TAU = 0.55` / `_HEDGE_DELTA = 0.5`, a `_hedge_swap(merged)` function (gated exchange of output
ranks 2 and the first structurally-different candidate in ranks 3-10), and the call site
`merged = _hedge_swap(_analog_merge(base, new))` plus a `hedge_fired` audit field. Reads only the files
the analog cell already reads (submission.csv, test.parquet, train.parquet, pc_mass/off/smiles.npy);
acts only where the overlay inserted a candidate; rank 1 never moves; per-molecule and global failure
paths return the list unchanged / leave submission.csv byte-identical (session guard, min_new_frac,
column/order/round-trip/concurrent-change checks and atomic replace are the shipped cell's, unchanged).
Version `analog-1.2.0-hedge`.

Validation: compiles (`py_compile`); diff vs the shipped cell is the hedge only (+66/−15 lines, all
accounted for above); `_hedge_swap` reproduces the bench `h2swap` arm on **307/307** dumped lists with
0 mismatches (`an_hedge_celltest.py`); the arm logic passes the synthetic unit tests in
`an_hedge_synthetic.py` (rank-1 lock, no-fire, no-swap-in, g25 partition). No end-to-end Kaggle run was
possible offline.

## 6. What this does not establish

- The board's firing rate and per-fired-row gain are unmeasured (no board probes allowed). The +0.0026
  projection assumes both transfer from the SIM bench.
- Cold instrument B was not rebuilt (`an_slots.md` skipped it for the same cost reason). Cold is
  measured on instrument A only, where the hedge structurally cannot fire; on B, cold would shrink the
  echo population (weaker analogue votes → fewer high-tan rank 2s) and with it the effect, toward 0.
- The δ=0.60 upgrade (12W/0L vs 8W/0L, CI up to +0.0103) is post-hoc. One more pre-registered
  split-half run on a fresh bench half could promote it; selecting it from this run's test half would
  not be evidence.
- The 8 winners are 8 molecules; the bootstrap CI accounts for that (its lower bound stays above 0 on
  the test half), but the effect is one rank-2 slot on 3 % of molecules, not a distribution shift.

## 7. Reproduce

```
py -3.14 -X utf8 analysis/deepseek/an_hedge_a_dump.py --nb analog_var_neighbors_2ad.parquet --out an_hedge_a_warm.json --workers 6
py -3.14 -X utf8 analysis/deepseek/an_hedge_a_dump.py --nb an_cold_enveda_neighbors.parquet --out an_hedge_a_cold.json --workers 6
py -3.14 -X utf8 analysis/deepseek/an_hedge_b_dump.py --out an_hedge_b_warm.json --workers 8
py -3.14 -X utf8 analysis/deepseek/an_hedge_eval.py --dump an_hedge_a_warm.json --tag a_warm
py -3.14 -X utf8 analysis/deepseek/an_hedge_eval.py --dump an_hedge_a_cold.json --tag a_cold
py -3.14 -X utf8 analysis/deepseek/an_hedge_eval.py --dump an_hedge_b_warm.json --tag sim
py -3.14 -X utf8 analysis/deepseek/an_hedge_decomp.py      (tau profile, fired-row decomposition)
py -3.14 -X utf8 analysis/deepseek/an_hedge_eyeball.py     (per-row verification)
py -3.14 -X utf8 analysis/deepseek/an_hedge_sens.py        (gate sensitivities)
py -3.14 -X utf8 analysis/deepseek/an_hedge_synthetic.py   (arm unit tests)
py -3.14 -X utf8 analysis/deepseek/an_hedge_celltest.py    (cell: compile + diff + 307/307 match)
```

Artifacts: `work/an_hedge_a_warm.json`, `work/an_hedge_a_cold.json`, `work/an_hedge_b_warm.json`,
`work/an_hedge_eval_{a_warm,a_cold,sim}.json`, `an_hedge_cell.py`. No files outside `analysis/deepseek/`
were written; no Kaggle, web, git push, or submission. Wall time ≈ 45 min compute (A warm 287 s, A cold
208 s, B 1244 s, the rest < 2 min).
