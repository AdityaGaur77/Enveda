# AN-VETO — a rare rank-1 override from overwhelming analog evidence

**Verdict: NO-GO. Ship nothing; keep the fixed 5-slot analog merge at ranks 2,4,6,8,10.**

The rare gate cannot be made to fire on the rows where it is right. The literal reading of
"overwhelming analog evidence" — the anchor that cast the candidate's winning vote has cosine
≥ 0.90 **and** the candidate's Tanimoto to that anchor is ≥ 0.90 — fires **three times in 464
instrumented rows and is wrong all three times**: once on the real SIM bench (firing on a base
rank-1 row whose truth is already at rank 1, replacing it with a molecule that is a Tanimoto-1.000
duplicate of an anchor), and twice on the warm analog bench (both on rows whose truth is nowhere in
the list). On the cold analog bench it never fires at all. With the stricter top-cosine-anchor
version (`top1_mc` and `tan_top1`) it fires twice and is still wrong both times.

The reason is not a bad threshold, it is a wrong premise. **Overwhelming similarity measures
anchoring, not correctness.** On the present bench, candidate precision *falls* as the evidence
gets stronger: 4.3% in the Tanimoto 0.6–0.8 bin and **0.0% at Tanimoto ≥ 0.8**, where the veto is
supposed to live. The precision needed for a rank-1 override to break even is about **0.38**;
no measured region of the present bench exceeds **0.051**.

What is left once the rare gate is dropped is not a veto: the only positive configuration
(`candidate score beats base rank-1 score by ≥4σ`) fires on **~92% of absent rows** and 7.8% of
present rows, wins **0 of 24** present-side fires, and gets its entire positive board number from
the absent side. That is slot allocation in disguise, and it is the question `an_slots.md` already
answered NO-GO.

---

## 0. Defaults rejected

Three approaches most people reach for first, and why each fails on this data.

**1. "Gate on the similarity itself."** Define overwhelming evidence as anchor cosine ≥ 0.9 and
Tanimoto(candidate, that anchor) ≥ 0.9, and override rank 1 whenever it passes.
*Rejected:* those are the two **anti-predictive** features on the bench that matters. AUC for
"candidate is the truth" is **0.433** for `top1_mc` and **0.421** for `a_mc` — both below chance.
The gate fires 3 times in 464 rows and is wrong 3 times. Tanimoto ≥ 0.8 has candidate precision
0.0% on B and no rows at all on cold A. The metric is doing what it was built to do — finding
near-duplicate analogs — and a near-duplicate analog is exactly what a confidently-wrong candidate
looks like.

**2. "Grid-search the thresholds and ship the best cell."** Sweep cosine, Tanimoto, margin, z against
the base's own score, and anchor count; take the cell with the best board Δ.
*Rejected:* **zero of the 639 tested cells have a positive Δ on the B fit half** (maximum exactly
0.000). The search has nothing to select. The best full-bench cell is the `z1 ≥ 4` rule, and its
positive board number is entirely the absent side; on present rows its fit and test halves are both
−0.022.

**3. "Lower the bar until the override fires often enough."** A soft gate, or no gate, on the theory
that the analog channel is strong enough on average.
*Rejected:* unconditional rank-1 override is **5 wins / 171 losses** on the present bench (mean
Δ −0.326). The frequent configuration that looks positive is not a veto — it fires on 92% of
absent rows, which is a default, not an exception, and it is just the shipped insert promoted from
rank 2 to rank 1.

A fourth candidate worth naming: **use the vote score alone** (`score`, no reference to the base's
own confidence). AUC 0.532 on B. Noise.

---

## 1. Why the report is organized this way — four choices, three checks each

| choice | could it fit another project? | what most try first | one sentence why it fits *here* |
|---|---|---|---|
| **Veto = rank-1 replacement with fixed membership**: `[cand] + base25[:24]`, old rank 1 → 2, old rank 25 dropped | Yes — any ranker with a second channel and a known top-1 slot value | Insert-and-renumber, or a full re-merge | `budget.md`: rank 1 carries **0.440** of the board and ranks 2–5 only **0.085**, so rank-1 identity is the only lever; holding membership fixed isolates it from the slot-count question |
| **Two instruments mixed by board share**: B (real SIM lists) for present rows at 0.612, cold A for absent rows at 0.388 | Yes — any two-regime evaluation where each instrument can only see one error | Measure only on the analog bench, because that is where the rescues are | B cannot show benefit (truth already in base 306/307) and A cannot show cost at rank 1 (base top-1 ≈ 0), so neither alone can answer the board question |
| **Gate on measured candidate features plus the base's own score**, fit/test by md5 parity | Yes — any gated override | Tune on the full bench and report the best point | With 8 positives on B, full-bench tuning is memorisation; the parity split is the only honest check available at this sample size |
| **Δ = `1/r_new − 1/r_base`**, 0 if absent, rank 25 drops to 0 | Yes — any MRR@25 objective | Report top-1 accuracy or nDCG | It matches the leaderboard metric exactly and makes the two instruments additive at their board shares |

---

## 2. The decision is one comparison

A rank-1 override fires on a row. Two things can happen:

- the candidate is the truth and the base had it at rank *k*>1 → truth goes *k*→1, gain `1 − 1/k`;
- the base rank 1 was already right → the truth goes 1→2, loss **0.5**.

So the expected Δ per fire is approximately `p_c·0.8 − 0.5·p_b`, where `p_c` is candidate precision
on fired rows and `p_b` is the rate at which the base rank 1 was already correct. Break-even at
`p_b ≈ 0.6` (the present bench) needs

```
p_c ≥ 0.5·p_b / 0.8 ≈ 0.38
```

The present bench's overall candidate precision is **0.026**, its best measured region is **0.051**,
and the best gate by wins-minus-losses over 639 cells is **1W / 5L**. That is a 7–15× shortfall,
not a tuning gap.

---

## 3. Instruments

| bench | rows | base top-1 | base MRR@25 | shipped-merge MRR@25 | absent from base | top new key is truth |
|---|---|---|---|---|---|---|
| **B** real SIM final-25 | 307 | 0.567 | 0.7534 | — | 1 | **0.026** (8/307) |
| **A warm** analog | 100 (89 with vote) | 0.02 | 0.0302 | 0.2290 | 90 | **0.360** (32/89) |
| **A cold** analog | 100 (68 with vote) | 0.02 | 0.0302 | 0.0928 | 90 | **0.147** (10/68) |

The last column is conditioned on having an analog vote, so its denominator is 89/68. Everything
else is over all 100 rows. The eval subset (rows with a vote) therefore reports slightly different
base numbers: top-1 0.022 warm / 0.015 cold, absent 80 / 60.

The asymmetry is the whole problem: on B the base already ranks the truth, so the analog vote's top
*new* key is almost never it; on A the base has missed it, so the vote's top new key often is. A
gate sees only candidate-level evidence, and it has to infer *which regime this row is in* from
features that describe the candidate, not the base. It cannot.

A-base reproduction: base MRR@25 0.0302 matches `an_full.md`'s rank model; shipped-merge 0.2290
against `an_full`'s 0.2283 (tie-break in `merged_list`). The two analog benches have the *same* base
rank histogram by construction (90 absent, 2 at rank 1, and eight rows at ranks 2,5,15,16,20,21,22,23),
so their identical base MRR@25 is expected, not a copy error.

Note on the last column: on A it counts the rows where the vote's top new key is the query's own
library row — the legitimate rescue. On B that row is already inside the base-25, so it cannot be a
"new" key, which is why the rate collapses to 0.026.

---

## 4. What discriminates, and what does not

AUC for "the candidate is the truth", rows where a candidate exists:

| feature | B (n=307, 8 pos) | A warm (n=89, 32 pos) | A cold (n=68, 10 pos) |
|---|---|---|---|
| `top1_mc` top-anchor cosine | **0.433** | 0.629 | 0.502 |
| `a_mc` candidate's anchor cosine | **0.421** | 0.641 | 0.516 |
| `a_tan` candidate↔its anchor | 0.617 | 0.631 | 0.541 |
| `tan_top1` candidate↔top anchor | 0.571 | 0.725 | 0.670 |
| `z1` margin over base rank 1, σ | 0.585 | 0.682 | **0.741** |
| `z` margin over base mean, σ | 0.571 | 0.684 | **0.769** |
| `marg` raw margin | **0.649** | **0.734** | 0.547 |
| `nanc` anchor count | 0.495 | 0.511 | 0.348 |

Two facts matter. First, the task's suggested evidence signals (`top1_mc`, `a_mc`) are the two
**worst** on the present bench — worse than a coin. Second, the only features that work on cold A
are **relative to the base's own score** (`z`, `z1`), i.e. they detect "the base is unsure", not
"the analog evidence is right".

Precision by evidence strength, on the present bench:

| Tanimoto(cand, anchor) | n | P(cand is truth) | P(base rank 1 is truth) |
|---|---|---|---|
| 0.0–0.4 | 63 | 0.016 | 0.619 |
| 0.4–0.6 | 130 | 0.023 | 0.623 |
| 0.6–0.8 | 92 | **0.043** | 0.467 |
| 0.8–0.9 | 14 | **0.000** | 0.571 |
| 0.9–1.0 | 8 | **0.000** | 0.375 |

The veto lives in the last two rows. They are empty of correct candidates and contain a
disproportionate number of rows where the base is already right.

---

## 5. The gates

Named "overwhelming evidence" variants, full bench:

| gate | B fired | B W/L/T | A warm fired | W/L/T | A cold fired | board Δ cold |
|---|---|---|---|---|---|---|
| `a_mc≥.90 a_tan≥.90 z1≥2` | 1 | **0/1/0** | 2 | 0/0/2 | 0 | −0.0013 |
| `a_mc≥.90 a_tan≥.90 z1≥2 marg≥.10` | 1 | 0/1/0 | 2 | 0/0/2 | 0 | −0.0013 |
| `a_tan≥.90 z1≥2` | 3 | **0/2/1** | 4 | 0/0/4 | 0 | −0.0026 |
| `z1≥4` (no similarity bar) | 24 | **0/17/7** | 76 | 31/0/45 | 59 | **+0.0425** |
| `z1≥4 nanc≥2` | 21 | 0/15/6 | 75 | 31/0/44 | 47 | +0.0127 |

`T` is not a no-op: it means base rank ≥ 2 and the candidate is not the truth, so the truth moves
down one rank and Δ is a small negative (−0.002 to −0.17). The only true no-op is the rarer case
where the candidate duplicates a row already in the base list.

The named gate's three fires, spelled out:

| bench | key | base rank | candidate truth? | a_mc | a_tan | top1_mc |
|---|---|---|---|---|---|---|
| B | `m_s2ca88` | **1** | no | 0.973 | **1.000** | 0.973 |
| A warm | `AHSCPFJTOKRTJP` | absent | no | 0.984 | **1.000** | 0.984 |
| A warm | `HUQUUNGPBAKTII` | absent | no | 0.948 | **1.000** | 0.950 |

Every fire is a candidate that is a Tanimoto-1.000 copy of an anchor. On B the truth was already at
rank 1, so the fire costs 0.5; on A the truth is at merged rank 4 (that row's truth is an entirely
different compound), so the fire buys nothing. This is the mechanism, not an anecdote: the channel's
most confident output is "an anchor is in the library", and an anchor is not the answer.

Fit/test, md5 parity, gate fitted on the fit half and frozen:

- **0 of 639 cells** have a positive present-side Δ on the fit half. Max = 0.000.
- Best present-only fit cell (`a_mc≥.95 a_tan≥.85 z1≥0`): fit +0.004 (one fire), test **−0.0022**
  (one fire, one loss).
- The `z1≥4` cell: present Δ −0.0220 fit / −0.0224 test; board +0.0449 fit / +0.0402 test;
  paired bootstrap on the test half **+0.0402 [−0.0048, +0.1006]**.

---

## 6. Ceilings

Fire exactly when the candidate is the truth — an oracle no gate can reach:

| bench | rows | weighted board contribution | composition |
|---|---|---|---|
| B present | 8 | **+0.00182** | 5 wins, 3 no-ops (duplicate of a ranked row) |
| A warm absent | 32 / 80 | +0.1552 | 32 wins, 0 losses |
| A cold absent | 10 / 60 | **+0.0647** | 10 wins, 0 losses |

The present-side oracle is **+0.0018**. Even perfect candidate discrimination cannot move the
present side; the entire hypothetical value of the veto is the absent side. Any implementable gate
must therefore (a) fire almost exclusively on absent rows and (b) be right on ~1 in 6 of them.
The only cell that does both is `z1≥4`, and it does so by firing on 92% of cold absent rows.

---

## 7. The one positive configuration, and why it is not a GO

`z1 ≥ 4` — candidate's vote score exceeds the base rank-1 score by four standard deviations of the
base score distribution:

| side | fires | W/L/T | per-fire Δ | weighted |
|---|---|---|---|---|
| B present | 24 / 307 (7.8%) | **0 / 17 / 7** | −0.393 | **−0.0222** |
| A cold absent | 55 / 60 (92%) | 10 / 0 / 49 | +0.169 | +0.0647 |
| **board (cold)** | | | | **+0.0425** |

It is positive in both halves, and its test CI still straddles zero. But:

1. **It is not rare.** It fires on **92% of absent rows** on both analog benches (74/80 warm,
   55/60 cold). A rule that fires on essentially every row where the base is unsure is a default
   policy, not a veto.
2. **It never wins on the present side.** 0 wins, 17 losses, 7 further small losses (the truth
   shifted down one rank) out of 24 fires. The present side is not neutralised by ties; it is
   uniformly negative.
3. **It is slot allocation in disguise.** "Fire when the base's own top score is weak" is the
   `an_slots.md` question — use the analog channel more aggressively when base confidence is low —
   and that report already measured rank-1 allocation as a loss against the 0.44 rank-1 share.
4. **Its value is unmeasurable at rank 1 on cold A.** 60 of 68 cold rows are absent from the base,
   and the base rank 1 is wrong on all but one, so a fire on an absent row *cannot* lose; the
   measured +0.169 per fire is the oracle rate, not an edge. On the present bench, where a fire can
   lose, it goes 0-for-24.

If someone wants to pursue it, it needs the full `an_slots` slot accounting and a cold-only,
cap-corrected evaluation. It is not this report's GO and I am not shipping a cell for it.

---

## 8. Leak audit

The task requires excluding the query's own InChIKey-14. Here is exactly what was excluded and what
was deliberately kept.

- **The query is never one of its own anchors.** Checked all three neighbor parquets by `libkey`:
  `analog_var_neighbors_2ad.parquet` **0/89**, `an_cold_enveda_neighbors.parquet` **0/68**,
  `an_slots_nb_warm.parquet` **0/310**. No row has a self-anchor at any `prank`, and none at rank 1.
  This is the real leak, and it does not exist.
- **The query's own library row is kept in the candidate pool.** That row is the structure the
  system must rank; it is how the analog vote rescues a truth the base missed. This is not the
  query's *identity* being used — every library row is scored identically, by
  `max_j mc_j^4 · Tanimoto(row, anchor_j)`. I first removed the query from the pool as a belt-and-
  braces measure; both A benches then collapsed to **zero retrieval** (base MRR 0.0, shipped-merge
  0.0, 100/100 absent). That collapse is the proof the bench measures *re-ranking of library rows*,
  not invention of new structures, and that removing the row destroys the measurement. Reverted.
- **B has no self-row problem, because B's key is a `mid` and its candidate rows are the shipped
  merge's inserts.** The merge dedupes against the base list, so the only overlap is the 18 duplicate
  inserts below. The truth being in the base-25 for 306/307 rows is by design — the library must
  contain the answer — and is exactly why the present bench cannot measure rescue.
- **The warm bench is leak-adjacent** (`an_cold.md`: 96.2% near-identical anchors). Cold is treated
  as the honest instrument; warm is reported for continuity with earlier reports only.

One incidental finding, recorded because it touches every veto number: the shipped merge dedupes by
InChIKey-14 imperfectly. On B, **18/307** rows have the truth present both in the base-25 and as a
"new" insert (3 of them at base rank 1). So "candidate" sometimes means "duplicate of a row already
in the list", which makes the override a no-op (Δ = 0) rather than a rescue on those 3 rows. It does
not change the verdict — those are the 3 no-ops in the 8-row oracle, and no gate actually fires on
them.

---

## 9. How this differs from the earlier reports

- **`an_full.md`** argued the analog channel should *always* occupy rank 1 (`lock1`). This report
  tests the opposite polarity — override rank 1 *only* on overwhelming evidence. The measurement
  says the rare gate selects precisely the rows where the channel is confidently wrong, so the
  conditional version is worse on present rows than both the shipped merge and doing nothing. It
  differs in polarity and in that it measures the gate's own error, not the channel's average
  precision.
- **`an_order.md`** fused insert-before/after at fixed slots, changing order but not rank-1
  membership or slot count. This report changes rank-1 membership only and drops base rank 25. It
  reuses `an_order`'s corrected board arithmetic (0.440 / 0.085 / 0.033 / 0.388).
- **`an_slots.md`** is the closest prior and already returned NO-GO for rank-1 allocation, on the
  argument that channel top-1 precision (0.326 warm, 0.34 typical, 0.12 cold) sits below the base's
  rank-1 precision (0.44 on the board). This report is the gate-level version of the same
  comparison, and it agrees. The new content is *why a better gate cannot repair it*: the features
  that look like overwhelming evidence have candidate precision 0.0 in the region where they fire,
  and the only feature that separates the two regimes (margin over the base's own score) separates
  them by firing on 92% of absent rows — which is slot allocation, not a veto. This is not
  independent evidence against rank-1 allocation; it closes the "but a cleverer gate might" loophole
  that `an_slots` left open.
- **`an_hedge.md`** supplied the protocol reused here: md5(key) parity split, paired bootstrap
  (4,000 draws), MRR@25.
- **`an_mix.md` does not exist.** Only `work/an_mix_bench.out` and `work/an_mix_results.json`
  remain. The artifact's share table matches `budget.md` exactly (0.44 / 0.085 / 0.033 / 0.388,
  `s_tot` 0.946) and its gate table fires on ~81% of rows on both sides. I use the **shares**, not
  the report, and I treat none of its numbers as evidence here. Its shipped-5 cap-corrected present
  deltas (+0.0258 warm, +0.0176 cold) are slot-insert quantities and are not comparable to a
  rank-1 override.

---

## 10. Reproduce

```
cd C:\Users\adity\Downloads\Enveda

# instrument A (analog bench): base-25 + analog-vote decomposition, leak-checked
py -3.14 -X utf8 analysis/deepseek/an_veto_dump_a.py --nb analog_var_neighbors_2ad.parquet   --out an_veto_a_warm.json --workers 5
py -3.14 -X utf8 analysis/deepseek/an_veto_dump_a.py --nb an_cold_enveda_neighbors.parquet    --out an_veto_a_cold.json --workers 5

# instrument B (307 real SIM final-25 lists)
py -3.14 -X utf8 analysis/deepseek/an_veto_feats_b.py

# the numbers in this report
py -3.14 -X utf8 analysis/deepseek/an_veto_eval.py      # named gates, fit/test, profiles
py -3.14 -X utf8 analysis/deepseek/an_veto_diag.py      # AUCs, precision-by-evidence, oracle
py -3.14 -X utf8 analysis/deepseek/an_veto_board.py     # board mixture, bootstrap CI, literal fires
py -3.14 -X utf8 analysis/deepseek/an_veto_within.py    # within-list sensitivity (reorder, no insert)
py -3.14 -X utf8 analysis/deepseek/an_veto_audit2.py    # anchor-level self-leak audit
```

Files: `an_veto_eval.py`, `an_veto_diag.py`, `an_veto_board.py`, `an_veto_numbers.py`,
`an_veto_within.py`, `an_veto_dump_a.py`, `an_veto_feats_b.py`, `an_veto_stats.py`,
`an_veto_audit2.py`; outputs under `analysis/deepseek/work/an_veto_*.json` and
`work/an_veto_run.log`.

---

## 11. Decision

**NO-GO.** No `an_veto_cell.py`. The shipped merge stays at ranks 2,4,6,8,10.

The veto was a reasonable hypothesis: if the analog channel cannot win the rank-1 slot on average,
perhaps it can win the few rows where its evidence is overwhelming. It can't. Overwhelming evidence
in this channel means "one of the query's analogs is in the library", and that is exactly the
population where the candidate is not the truth. The mechanism that makes the analog vote valuable
on absent rows — ranking the query's own library row by resemblance to its neighbors — is the same
mechanism that makes its most confident output wrong on present rows. No threshold over these
features separates the two, because the features describe the candidate, while the thing that
decides the payoff is whether the base already had the answer.

If the board's absent bucket is real (0.388) and someone wants to attack it, the honest lever is the
one `an_slots.md` and `an_mix` were already pulling: the shipped 5-slot insert, cap-corrected,
measured on cold. Rank 1 is not the place to spend that risk.
