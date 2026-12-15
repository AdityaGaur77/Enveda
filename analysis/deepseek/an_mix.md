# AN-MIX — one board-weighted bench: what the analog cell is worth, and whether (2,4,6,8,10) is the right slot set

**Verdict.** The shipped five-slot cell is worth **+0.046 board MRR** (95 % paired bootstrap
+0.035 … +0.058, P(≤0) = 0/4000), i.e. **0.560** on top of the 0.514 pre-cell board. Corrected for
the absent panel's excess coverage the defensible figure is **+0.026** [0.018, 0.033] (≈ 0.540).
No fixed position plan beats it on the measured panel: the best alternative, (2,5,8,11,14), is
0.0017 *worse* with the paired CI below zero. Under the coverage correction the single insert at 2
edges ahead (+0.032 vs +0.026), so the slot set is not identified by these assets — keep
(2,4,6,8,10) and do not change `analog_cell.py`. The second axis, absent share: (3,5,7,9,11)
overtakes the shipped plan below **0.307** against the measured 0.410. A gate on the ±10 ppm window
fails on a disjoint test half on both libraries — the best stable rule keeps 87 % of the warm value
and 55 % of the cold, against a ceiling of +0.015 for any gate.

## Defaults rejected

**D1 — Report the present-side insert cost and stop.** This is the `an_stackaudit` / `an_slots`
reflex: score the v66-SIM list, see −0.061, conclude the inserts hurt.
*Could it be another project's answer?* Yes, this is the generic "reranker displaces a good item"
measurement. *Is it the first thing anyone would make?* Yes, it already exists twice in this repo.
*Does it fit here?* No, and the bench shows why: 41 % of board queries have no truth in the parent
list at all, so a cost with no gain is the wrong objective, and on the present panel alone the
argmax plan is (11,12,13,14,15) at −0.0003 — a plan that buys nothing.

**D2 — Multiply a coverage fraction by an mrr5 and call it the cell's value.** This is the
`analog.md` / `an_var` reflex (+0.0775 and +0.0379, same data, factor two apart).
*Another project?* Yes, any coverage × quality product. *First thing?* Yes, and it was produced
twice with two different metric conventions. *Fits here?* No: `1/(2r)` applied to a rank that is
already an emitted position halves the value, an 0.887 coverage factor is multiplied in on top of a
metric that already carries the zero rows, and neither version can price a position set. Both
collapse onto the same +0.075 once the conventions are undone (see Reconciliation).

**D3 — Grid the positions on the SIM list panel and take the argmax.** The reflex of every
"just optimize the merge" attempt. *Another project?* Yes. *First thing?* Yes. *Fits here?* No,
because the SIM panel is not the board: truth sits at rank 1 in 57 % of SIM rows against a 0.44
board share, and ranks 2–5 are 40 % of SIM rows against 9.5 % of the board. The panel's argmax,
(11..15), is worth +0.014 on the board — a third of what the shipped plan is worth.

What is left after those three is the actual job: one mixture, present panel reweighted to the
board's buckets, absent panel carrying the gain, and a CI that resamples both panels.

## What `an_slots.md` already answered, and what this is not

`an_slots` measured, on v66-SIM only and unweighted, that the shipped five-slot insert costs
0.75344 → 0.69200 (**−0.0614**) and that slot counts 2/3/5/7 and the rank-1 rules do not recover
it; it also tested thresholds on each instrument separately and found none. It never priced
positions 3–15 (only counts), never valued the absent side, never weighted anything by the board,
and produced no interval. This task takes the merge as measured, adds the 41 % of the board that
has no parent truth, and prices arbitrary fixed position sets on the mixture.

## Bench

One row set, one weight, one value rule.

**Present panel** — the 307 `ok` rows of `an_slots_score_warm.json` (306 with a base rank, one
rescued-by-insert). Scored through the deployed path (`max cos⁴ · Tanimoto`, top-5 new at the
plan's slots, dedup on stereo-stripped canonical SMILES, truth found by the frozen IK14 key).
Reproduction check: shipped MRR over the 307 rows is **0.69200**, matching `an_slots` exactly.

**Weights** — the board's measured shares, `rank1 0.440`, `ranks 2–5 0.085`, `ranks 6–25 0.033`,
`absent 0.388`, normalized by 1/0.946. The 174/124/8 present rows are stretched to those bucket
totals; within a bucket the rank shape stays as SIM measured it. These are the post-cell shares, so
the weights describe the board after the insert; `budget.md`'s no-insert anchor puts 0.481 of mass in
the present buckets, 0.109 below the 0.590 here, which is roughly the inflow the cell is meant to
create. Check: the weighted no-insert value is **0.5102** against the board's 0.514.

**Absent panel** — 100 `big_depth` class-3 truths, truth's rank in the deployed analogue order.
Value of a plan on such a row is `1/position` when the analogue rank is among the inserted slots,
0 otherwise; the base contributes nothing there. Warm (full library built from train, the
deployed condition) and cold (no `enveda-180`) enter at equal weight, with warm-only, cold-only
and colder (also no `pluskal_ms2`) as sensitivities. `rank_m*_amax` and `mrr5_merge` carry a
different convention (mean 1/(2r) over the full fused list) and are not used for pricing;
`rank_amax` is validated against `mrr5_merge['rank_amax']` = 0.21842 = mean(1/(2·rank_amax)) for
the shipped slots.

**Merge** — inserts occupy their slots, the base keeps its order around them: under 2,4,6,8,10
base rank 1 stays at 1, rank 2 → 3, rank 3 → 5, rank 4 → 7, ranks ≥ 6 shift by five. That is the
whole −0.0614, and it is why a plan starting at 3 costs almost nothing present-side.

## Results

Δ is versus no insert, in board MRR units, on the present + warm/cold mixture. CI is a 4000-draw
stratified bootstrap (present resampled within buckets, absent resampled iid, panels independent).
"vs shipped" is the paired difference on the same draws. Boundaries come from `an_mix_pairci.py`;
the 5000-draw run in `work/an_mix_final.txt` moves them by at most 0.0004.

| plan | Δ pair | 95 % CI | Δ warm | Δ cold | Δ colder | vs shipped (pair) |
|---|---|---|---|---|---|---|
| **2,4,6,8,10** | **+0.0461** | +0.0353 … +0.0577 | +0.0745 | +0.0178 | −0.0048 | — |
| 2,5,8,11,14 | +0.0444 | +0.0336 … +0.0559 | +0.0714 | +0.0174 | −0.0035 | −0.0017 [−0.0027, −0.0007] |
| 2,4,6 | +0.0439 | +0.0328 … +0.0559 | +0.0701 | +0.0177 | −0.0043 | −0.0022 [−0.0038, −0.0008] |
| 2,6,7,8,9 | +0.0437 | +0.0330 … +0.0552 | +0.0708 | +0.0166 | −0.0037 | −0.0024 [−0.0039, −0.0010] |
| 2,4 | +0.0432 | +0.0322 … +0.0548 | +0.0699 | +0.0166 | −0.0040 | −0.0029 |
| 3,5,7,9,11 | +0.0395 | +0.0321 … +0.0473 | +0.0594 | **+0.0197** | **+0.0034** | −0.0066 [−0.0105, −0.0029] |
| 3,6,7,8,9 | +0.0384 | +0.0313 … +0.0460 | +0.0581 | +0.0187 | +0.0034 | −0.0077 |
| 2,3,4,5,6 | +0.0382 | +0.0271 … +0.0499 | +0.0692 | +0.0072 | −0.0182 | −0.0079 |
| 2 only | +0.0344 | +0.0234 … +0.0463 | +0.0569 | +0.0119 | −0.0025 | −0.0117 [−0.0163, −0.0075] |
| 4,5,6,7,8 | +0.0339 | +0.0282 … +0.0399 | +0.0506 | +0.0171 | +0.0031 | −0.0122 |
| 6,7,8,9,10 | +0.0231 | +0.0191 … +0.0272 | +0.0347 | +0.0116 | +0.0017 | −0.0230 [−0.0308, −0.0157] |
| 11,12,13,14,15 | +0.0136 | +0.0115 … +0.0159 | +0.0202 | +0.0070 | +0.0014 | −0.0325 |

Reading the table: every plan is positive (the absent side returns 4× the present cost), the
shipped order wins, and the deep plans are the ones that would win a present-only argument and lose
the board. The full 21-plan table is in `work/an_mix_final.txt`.

**The cell.** 0.514 + 0.046 = **0.560** [0.549, 0.572] on the literal mixture; warm-only 0.588
[0.571, 0.606]; cold-only 0.532 [0.519, 0.546]. The 0.514 is the parent pipeline's board score —
the analog notebook's only board attempt failed closed at a tie when the PubChem tier dataset was
not attached, so **there is no post-cell board measurement**; this is a counterfactual on top of
the parent, not a scoreboard number.

## The absent panel asks for more than the board has

The warm panel implies the shipped plan places **0.197** of all queries into ranks 2–5; averaged
over warm and cold it is 0.135. The board measures **0.090** in that bucket, and that 0.090 also
contains the placements the parent already made there. The absent panel runs rich because it
conditions on "truth needs an analogue hit" and then lets 34 % of those rows hit at analogue rank 1.

Forcing each plan's inflow to fit the measured buckets gives a scale `f` = 0.664 for the shipped
slots (0.456 on warm alone), so the capped point estimate is **+0.0255** [0.018, 0.033] (≈ 0.540
[0.532, 0.547]). That cap is deliberately harsh — it also scales away the queries that legitimately
arrive from the cold side and ignores that pre-cell placements already sit in those buckets — so
treat +0.026 and +0.046 as the floor and ceiling of the same statement, not as two findings.

Under that same cap the ranking changes, and this is the one place the bench contradicts itself:

| plan | 2–5 inflow | f | capped Δ |
|---|---|---|---|
| 2 only | 0.094 | 0.952 | **+0.0322** [+0.0216, +0.0435] |
| 2,4,6,8,10 | 0.135 | 0.664 | +0.0255 [+0.0183, +0.0332] |
| 3,5,7,9,11 | 0.135 | 0.664 | +0.0251 [+0.0201, +0.0303] |
| 2,5,8,11,14 | 0.135 | 0.664 | +0.0249 [+0.0177, +0.0325] |
| 2,6,7,8,9 | 0.094 / 0.070 in 6–25 | 0.500 | +0.0149 [+0.0095, +0.0207] |

The single insert at 2 wins any correction of this kind, and the reason is level-free: gain per unit
of 2–5 occupancy is 0.74 for it against 0.66 for the shipped slots, so it packs more value into less
of the contested bucket and survives any scaling of that bucket. Which plan is right therefore
depends on a fact these two panels cannot settle: whether 34 % of hard truths really sit at the
analogue's first hit. The raw panel says yes and picks (2,4,6,8,10); the bucket-consistent reading
says no and picks (2,). Both are positive with CIs above zero, and the gap between them is smaller
than the correction's own scale. Keep the shipped order, because it is the best under the panel that
was measured rather than corrected, but call this a judgement now, not a measurement.

The absent share is a separate, weaker boundary: shipped cost/present 0.0255 versus gain/absent
0.149, and (3,5,7,9,11) at 0.0058 / 0.1046, cross at an absent share of **0.307**. The board says
0.410, so the shipped slots have about a quarter of headroom on that axis. Below 0.307 the plan
starting at 3 beats them, and it is also positive on the colder library, where the shipped slots
are −0.005.

## Gate: no, and not for lack of fitting

Half-split on a salted hash of the key, thresholds fitted on one half and applied to the other.
The two halves carry roughly half the mass each, so the test number is compared with the ungated
plan *on the same half*.

| library | split | ungated, that half | best fitted rule (test) | retained |
|---|---|---|---|---|
| warm | 0→1 | +0.0415 | +0.0360 | 87 % |
| warm | 1→0 | +0.0330 | +0.0288 | 87 % |
| cold | 0→1 | +0.0137 | +0.0072 | 52 % |
| cold | 1→0 | +0.0039 | +0.0022 | 57 % |

The rule is stable across splits — fire when the ±10 ppm window is below its 80th percentile
(fires on 80 % of present rows and 79 % of absent rows) — and it loses value on every split. The
reason is in the quintiles: every fifth is net positive on both panels, so skipping any of them
gives up more gain than it saves cost. (Quintiles are cut per panel — present rows by `n_cand`,
absent rows by `n_unique` — and the cells are sums in board units, so a column adds to its total.)

| window fifth (small → large) | present cost | warm gain | cold gain |
|---|---|---|---|
| q1 | −0.0037 | +0.0243 | +0.0103 |
| q2 | −0.0032 | +0.0195 | +0.0072 |
| q3 | −0.0027 | +0.0096 | +0.0036 |
| q4 | −0.0029 | +0.0240 | +0.0055 |
| q5 | −0.0025 | +0.0122 | +0.0062 |
| total | −0.0151 | +0.0896 | +0.0326 |

Cost is mildly concentrated in small windows (24 % of the present cost in the smallest fifth), gain
is not: the warm column is non-monotone and the cold column falls with size, so the best a
threshold can do is drop the weakest fifth, which costs 13 % of the warm value and 43–48 % of the
cold value on rows the rule never saw. A present-only logistic for P(base rank 1) over
`top1_score, gap, n_cand, n_agree, top1_cos, n_rows` gets test **AUC 0.586**, so the free rank-1
rows are not identifiable either.

The gate as specified — "insert only when truth-absent probability is high" — fares no better. A
logistic on the two list features both panels share (`log n_rows`, `log window size`) separates
absent from present rows with test **AUC 0.624–0.667**, so there is real signal. Fitted on one half
and applied to the other, its best threshold keeps **40–51 %** of the warm value across the two
splits, and 49 % / 13 % of the cold. The reason is arithmetic: per row, avoiding one present
cost saves 0.0255 while skipping one absent gain loses 0.149, so the break-even absent probability
is **0.146** against a base rate of 0.410. A rule has to fire almost everywhere to be worth having,
and at that point it is the ungated plan. The ceiling for any gate keyed on truth-absence is +0.0896
(all gain, no present cost) against +0.0745 ungated warm — **+0.0151**, and by construction the same
on cold. Nothing reachable gets there. Leave the gate out of the notebook.

## Reconciliation with the four earlier numbers

They were never in conflict; they were different slices of this table.

| source | number | what it actually is | corrected |
|---|---|---|---|
| `an_stackaudit` / `an_slots` | −0.061 | present-only, unweighted, 307 SIM rows | −0.0151 once the buckets carry board weight |
| `an_var` | +0.0379 | 0.3555 × mean(1/(2·emitted)) | ×2 for the doubled metric → +0.0757 ≈ warm +0.0745 |
| `analog.md` | +0.0775 | absent gain only, with 0.887 multiplied onto a metric that already carries the zero rows | coincides with +0.0745: its lower absent share (−0.012) offsets the present cost it omits (−0.015) |
| `an_order` | +0.02 … +0.05 | earlier mixture-style bracket | brackets +0.026 (capped) to +0.046 |

The three absent-side numbers land within 0.003 of each other once the `1/(2r)` convention is undone
and the present cost is accounted for; in `analog.md`'s case two omissions of similar size cancel,
which is why its headline happens to look right. That agreement, not any single earlier number, is
the reason to trust +0.046 as the uncorrected value.

## Files, reproduce

- `an_mix_present.py` → `work/an_mix_present_plans.json` (per-row ranks for 21 plans; ~17 min, 8 workers)
- `an_mix_final.py` → `work/an_mix_final.txt`, `work/an_mix_final.json` (weights, table, bootstrap, inflow)
- `an_mix_pairci.py` → `work/an_mix_pairci.json` (paired CIs per library, capped estimates)
- `an_mix_gate2.py` → `work/an_mix_gate2.log` (halved gate test, window quintiles, P(absent) gate)

The merge reproduction is the `shipped5` row of `an_mix_present.py`'s printed table: 0.69200 on the
307 rows and −0.06144 against the no-insert base, both identical to `an_slots`.

```
py -3 analysis\deepseek\an_mix_present.py
py -3 analysis\deepseek\an_mix_final.py
py -3 analysis\deepseek\an_mix_pairci.py
py -3 analysis\deepseek\an_mix_gate2.py
```

No positions file is emitted. The condition is "a plan beats the shipped slots with CI above 0", and
nothing does on the measured panel: every alternative's paired CI sits below zero. The one plan that
edges ahead under the coverage correction, (2,), does so by 0.007 on a correction whose own scale
(1.5× to 2×) is larger than that. Changing the shipped order on this evidence would be picking the
correction, not the data.
