# AN-XMODEL — when the scorer families disagree on rank 1, promote the loser's pick to rank 2

**Verdict: GO, scoped — for engine-1's pick only, at rank 2 only.** On the SIM bench (348 v66-SIM
molecules with their real final-25 lists — the an_hedge bench, which *does* store per-family ranks),
the loser that matters is **engine-1** (the base neural pipeline list the RRF consumes): when its
rank-1 differs from the shipped rank-1 (43 % of molecules), **engine-1's pick is the truth in 87 %
of those rows (131/151)** and the shipped pick is right in 3 %. Engine-1's pick already sits at
rank 2 on 68 % of fired rows, so the rule acts on 48/348
molecules (13.8 %): **insert engine-1's pick at rank 2** (rank 1 never moves, the 25-set never
changes). Split-half, md5 parity, fit 155 / test 193:

| half | fired | wins / losses / ties | ΔMRR@25 | 95 % paired CI |
|---|---|---|---|---|
| fit (n=155, variant chosen here) | 19 | 14 / 2 / 139 | +0.01757 | +0.0081 … +0.0286 |
| **test (n=193, frozen)** | 29 | 22 / 2 / 169 | **+0.01857** | **+0.0104 … +0.0272** |
| full (n=348) | 48 | 36 / 4 / 308 | +0.01812 | +0.0117 … +0.0249 |

Everything else the task asked for is a NO: **rank 3 is harmful** (−0.0422 — it pushes the pick *out*
of rank 2, where it already sits with the truth 92 % of the time), **GLACIER's pick is a bad second
bet** (P(truth | disagreement) = 0.265, arm −0.0262), and **engine-2 / popularity are dead families**
at rank 1 (their disagreement picks are the truth 0.4 % / 0.0 % of the time). The reverse risk is
real but tiny: today's rank 2 is the truth on 65 % of fired rows, and the rule touches only the 3
rows where that truth is *not* the engine-1 pick itself (all 3 measured losses, −1/6 each) plus one
diffuse shift loss (−1/20). If the board reproduces the firing and reverse-risk rates but **none**
of the wins, the cost is ≈ −0.0016; the rule breaks even at **8 %** of the SIM win mass transferring.

Composition (deployment order xmodel → analog 5-slot merge → hedge, replayed on the hedge dump's
307 lists): the analog cell pushes the promoted pick 2→3 on all 38 fired-and-merged rows, and the
incremental value **survives: +0.01186 [+0.0064, +0.0174] vs merge+hedge** (29W/3L). The replay
reproduces an_hedge's own number bit-exactly (+0.00434, 8W/0L, 49 fired), so the composition table
is the real interaction, not a re-implementation artifact. Board projection: unknown sign-free
upside, bounded downside (see §7); it moves few, clearly-signalled rows and no weights — the shape
the board facts ask for. Cell: `an_xmodel_cell.py` (fail-closed, validated 0/348 mismatches vs the
bench arm).

---

## Defaults rejected

The three approaches most people would try first, per the antialgorithm pre-registration:

1. **Re-blend the family scores with tuned weights / fit a stacker on the disagreement rows.**
   Rejected: this repo has already measured that bench-tuned re-scorer arithmetic does not transfer
   — `strongbase.md` §2-4 (the bench over-rewards a GL re-weight by 30-60× vs the board's −0.001;
   every arm collapses only when the base reaches a strength no leak-free bench reaches), and
   `hardbench` README (a +0.104 stand-alone learned gain becomes +0.003 through the deployed rail).
   The board fact sheet says bench re-scorer gains have *never* transferred. Not built.
2. **The rank-1 shield — never let the fusion move engine-1's pick off rank 1.** The obvious next
   step after seeing 87 %, and by far the biggest number on this bench (+0.198 full-bench, top-1
   0.552 → 0.914, §5). Rejected as a rule: the task pins rank 1 unchanged; `an_slots.md` measured
   **−0.30 MRR** the moment rank 1 moved; and the public Apex v180 lineage *ships* this shield
   (`SHIELD_LIB`/`SHIELD_CONS`) with both flags **off** in the deployed config — the board already
   paid for that answer. The SIM's engine-1 (top-1 0.914) is a library-easy artifact: SIM truths are
   in-library pool structures, the board's are 39 % absent. Reported as mechanism context only (§5).
3. **Consensus re-order of the top-5 by family votes (Borda/RRF over the four rank lists), or the
   insert-and-shift as the default move.** Rejected: channel-blind re-orders are what `an_slots.md`
   priced (−0.30), `blend.md` §2 measured every RRF re-blend losing 0.05-0.15 top-1 to its better
   input, and `an_hedge.md` measured the shift variant (+0.0013) losing to the exchange (+0.0043).
   Kept only the two positional moves the task names, at ranks 2 and 3, as arms.

Three checks on the choices I did make: (a) *could it fit another project?* — the bench choice
cannot (only this repo's `rank_rows.parquet` carries per-family ranks over real submitted lists);
the family choice cannot (engine-1 is this pipeline's base list); the move variants are generic but
the fit half, not taste, picked among them. (b) *what most would try first?* — the defaults were
r1bench as the bench (named in the task) and GLACIER as the loser family (the flashiest scorer);
both measured and rejected: r1bench's candidate order is truth-first by construction, so "where
does the row sit today" is undefined there, and GL's conditional is 0.265 vs engine-1's 0.868.
(c) *one sentence why here* — the SIM bench is the one instrument where the fusion's own rank-1
override is visible against a real submitted order, and engine-1 is the list the RRF step demotes.

---

## 1. Which bench, and what it stores

The task said: measure on the an_hedge SIM bench **if it stores per-family scores or ranks**. It
does — `work/out_v66-sim{0,1,2}/rank_rows.parquet` (the DUMP_ROWS artifact of the same runs that
produced an_hedge's 307 lists) carries, per candidate of the same fused list:

| column | family |
|---|---|
| `v_rank` | **engine-1** — the base neural pipeline's own 25-list (its pre-RRF `submission.csv`) |
| `e_rank` | **engine-2** — the prvsiyan two-ranker top-40 blend order |
| `pc_rank` | **PubChem popularity** order |
| `gl` | **GLACIER** score (89.8 % coverage) |
| `ice` | ICEBERG — non-null on 3.1 % of SIM rows (`ICE_MAX_MOLS=0`): **not measurable**, same verdict as `strongbase.md` §8 |
| `fused_rank` / `final_rank` / `sub_rank` | the pre-fusion RRF order / the submitted order (identical to `sub_rank` on 348/348) |
| `is_truth` | truth label (notebook's own `score_key` == truth-key convention, i.e. the metric identity) |

So the bench answer is: **the SIM bench itself**; r1bench and hardbench are not needed. They could
not answer the positional question anyway — r1bench's candidate order is truth-first by
construction (no real "today" to measure; `blend.md` §2 panel 2), and hardbench's list is a proxy
top-60 order, not a submission list.

Bench = 348 molecules with truth + a final-25 list (an_hedge's 307 = the subset that also has
analog anchors; the anchor requirement is not needed here). Baseline: shipped MRR@25 **0.73734**,
top-1 0.5517 (strongbase's 690-molecule replay: 0.7336 / 0.5464). Split: md5(mid) parity, fit 155 /
test 193 (an_hedge's exact convention, applied to `mid` instead of its dump key).

Leak-free: the rule reads only `v_rank` and the submitted order — no truth information enters any
gate; the identity is the notebook's metric convention (tautomer ik14 vs the truth key, own-key
matches excluded by construction); two independent checks found **0 molecules with a duplicate
metric identity inside the 25-list** (`an_xmodel_build.py` via `is_truth` counts,
`an_xmodel_hygiene.py` via f47 re-canonicalization), so every reorder effect is exactly computable.
No NIST, no Kaggle, no submission.

## 2. The diagnostic: who disagrees with the shipped rank 1, and who is right

| family | agree | fired | P(family pick = truth \| fired) | P(ship = truth \| fired) | P(truth@2 today \| fired) |
|---|---|---|---|---|---|
| **engine-1** (`v_rank`) | 197 | **151** | **0.8675** (fit 0.877 / test 0.859) | 0.0331 | 0.649 |
| engine-2 (`e_rank`) | 126 | 222 | 0.0045 | 0.7432 | 0.122 |
| popularity (`pc_rank`) | 8 | 301 | 0.0000 | 0.5880 | 0.272 |
| GLACIER (`gl` max) | 163 | 185 | 0.2649 | 0.3730 | 0.427 |

The task's premise reproduces almost verbatim: blend.md's "the better arm is right in 87 % of the
disagreements" shows up here as **0.8675** for engine-1. The other families fail the same test in
both directions — engine-2's and popularity's disagreement picks are essentially never the truth,
which is the mechanism, not a coincidence:

**Mechanism (measured, one table):** the frozen pipeline's RRF step (engine-1 × engine-2, α=0.6)
demolishes the base list's top, and the GL re-rank repairs about half of it:

| order | MRR@25 | top-1 |
|---|---|---|
| engine-1's own list (`v_rank`) | 0.94997 | 0.9138 |
| fused RRF order (`fused_rank`) | 0.54433 | 0.2443 |
| final submitted (`final_rank`) | 0.73734 | 0.5517 |

On engine-1-fired rows, the shipped rank-1 candidate is engine-2's pick 75/151 times (GL 16,
popularity 2, nobody's 34). So the "disagreement" the task describes is, on this bench, mostly the
RRF vote overriding a base pick that is right 87 % of the time — and the submitted order then
already holds that same candidate at rank 2 on 68 % of fired rows (103/151; 73 % when the pick is
the truth).

**Where the loser's pick sits today** (fired rows, submitted position): rank 2: 103, rank 3: 34,
rank 4: 8, ranks 5-8: 5, rank 17: 1; never outside the 25. When the pick is the truth (131 rows):
rank 2: 95, rank 3: 29, rank 4: 4, rank 6: 2, rank 7: 1. **The proposed move is a no-op on 103/151
fired rows by construction** (the pick is already at rank 2) — the rule acts on the other 48.

## 3. Arms and the split-half protocol

Arms: move family F's pick to rank k ∈ {2,3}, variant **ins** (remove + insert; the 25-set is
unchanged for an in-list pick) or **swap** (exchange with current rank k; no-op if the pick is
outside the list). Fired only when the pick exists, differs from the shipped rank 1, and is not
already at rank k. e2/pc excluded from arms (their conditionals are 0.0045/0.0000 — promoting them
is measured-harmful). Pre-registered: primary family engine-1; fit half chooses family × variant ×
rank by ΔMRR, ties break toward swap over ins (an_hedge precedent), rank 2 over 3, e1 over GL.

| arm | fit ΔMRR [CI] | test ΔMRR [CI] | full ΔMRR [CI] | fired (full) |
|---|---|---|---|---|
| **e1_ins2 (protocol pick)** | **+0.0176** [+0.0081, +0.0286] | **+0.0186** [+0.0104, +0.0272] | **+0.0181** [+0.0117, +0.0249] | 48 |
| e1_swap2 | +0.0174 [+0.0075, +0.0284] | +0.0186 [+0.0104, +0.0272] | +0.0180 [+0.0116, +0.0249] | 48 |
| e1_ins3 | −0.0491 [−0.0627, −0.0355] | −0.0367 [−0.0471, −0.0268] | −0.0422 [−0.0505, −0.0339] | 117 |
| e1_swap3 | −0.0488 [−0.0624, −0.0352] | −0.0367 [−0.0471, −0.0268] | −0.0421 [−0.0504, −0.0338] | 117 |
| gl_swap2 | −0.0459 [−0.0647, −0.0288] | −0.0105 [−0.0206, −0.0011] | −0.0262 [−0.0361, −0.0168] | 111 |
| gl_ins2 | −0.0302 [−0.0406, −0.0204] | −0.0067 [−0.0138, +0.0002] | −0.0171 [−0.0232, −0.0113] | 111 |
| gl_swap3 / gl_ins3 | −0.026 / −0.024 | −0.020 / −0.020 | −0.023 / −0.021 | 149 |

The fit half chose **e1_ins2** by +0.0002 over e1_swap2 (inside noise; both reported, the cell
ships the protocol pick). **Rank 3 fails for a structural reason, not a margin**: 103 of the 117
newly-fired rank-3 rows are rows where the pick sits at rank 2 — pushing it to 3 demotes the truth
92 times (95 of the 103 pick-at-2 rows are truths). "Also try rank 3" is answered: no, and the
reverse-risk table below is why.

## 4. Reverse risk — rows that are at rank 2 today and correct

On engine-1-fired rows, today's rank 2 is the truth **98/151 (65 %)**. The rank-2 rule's exposure
to them is 3 rows: 95 of the 98 have the engine-1 pick *itself* at rank 2 (the move is a no-op
there), and the remaining 3 are exactly the measured losses (truth 2→3, −1/6 each). The fourth
loss is a diffuse shift (pick at 17 inserts over a truth at 4 → 5, −1/20). Total loss mass
−0.0016 MRR vs win mass +0.0197. The loss rows eyeballed (`an_xmodel_eyeball.py`): engine-1 picked
a different scaffold, the fusion's rank 2 was the truth, the rule demotes it — the expected failure
mode, occurring at 6.3 % of arm-fired rows (3/48; rule-of-three 95 % upper bound ≈ 14 %), which would still net
positive at the SIM win mass (break-even at 8 %, §7).

For rank 3 the reverse risk is the whole story: it demotes *every* pick-at-2 row, 95 of which are
truths — hence −0.042. Do not ship rank 3.

## 5. The shield (mechanism context, not shippable)

Moving engine-1's pick to **rank 1** on fired rows: +0.1976 [+0.1666, +0.2296], top-1 0.552 →
0.914, 131W/5L. This is the honest size of what the RRF override costs *on this bench* — and the
reason it must not be read as a board estimate is triple: the SIM's engine-1 is library-easy
(top-1 0.914 vs the board base's ≈0.57; SIM truths are in-library detrained pool structures,
0.6 % absent, vs the board's 38.8 %), `an_slots.md` measured −0.30 MRR for rank-1 movement on the
board-shaped bench, and the deployed lineage already turned both shield flags off (`c02b`
`SHIELD_LIB=0, SHIELD_CONS=0`; public Apex v180 shipped them on). The rank-2 rule is the piece of
the shield's value that survives those three filters.

## 6. Composition with the shipped AN-HEDGE rule

Deployment order in one notebook: fusion list → **xmodel insert** → analog 5-slot merge → hedge
swap. Replayed on `an_hedge_b_warm.json` (307 molecules with anchors, its stored `ids25`/`truth_id`
supply the metric identities, so nothing is re-canonicalized):

| plan | ΔMRR@25 vs its own baseline | 95 % CI | W/L/T |
|---|---|---|---|
| analog merge alone vs raw list | −0.0614 | −0.0700, −0.0528 | 1/127/179 |
| **hedge vs merged (validation: an_hedge.md says +0.00434, 8W/0L)** | **+0.00434** | +0.0016, +0.0076 | 8/0/299 |
| xmodel → merge → hedge vs merged | **+0.0162** | +0.0106, +0.0221 | 36/3/268 |
| **B − A paired (xmodel's increment on top of merge+hedge)** | **+0.0119** | +0.0064, +0.0174 | 29/3/275 |

The hedge line reproduces an_hedge.md exactly — the replay is faithful. The interaction: the analog
merge inserts a new candidate at slot 2 on **38/38** xmodel-fired rows, pushing the promoted pick
to rank 3, and the hedge never swaps it back (0 rescues) — that −1/6 on 38 rows is the gap between
the +0.0181 stand-alone and the +0.0119 composed value. The two rules do not conflict (hedge fires
49 times in both plans), and xmodel's wins survive the merge because rank 3 still beats where the
truth was. An unmeasured variant (analog merge skips slot 2 on xmodel-fired rows) would recover
part of the gap; it needs its own bench run and is not proposed here.

## 7. Board projection, and what could break it

- **What transfers and what does not.** The rule's board value rests on P(engine-1's pick = truth |
  the shipped rank-1 differs), which is **0.868 on the SIM and unmeasurable offline for the board**.
  The SIM conditional is flattered by the library-easy truths (engine-1 top-1 0.914 here vs ≈0.57
  for the board's base list). If the board conditional is half the SIM's, the per-fired-row gain is
  roughly halved; the firing rate (13.8 %) and the reverse-risk rate (2.5 % of fired rows) are the
  other two unknowns. Board MRR mass sits differently too: rank 1 carries 44 % of board MRR, the
  rule never touches rank 1, and the board's 38.8 % absent-truth rows contribute exactly Δ=0 by
  construction (membership never changes).
- **Break-even and downside.** With the SIM's firing and reverse-risk structure, the rule breaks
  even at **8 %** of the SIM win mass (0.55 loss / 6.86 win). Full sign-flip — same firing and
  reverse-risk rates, zero wins — costs ≈ −0.0016 board-unscaled. That bounded, structure-safe
  profile (rank 1 fixed, 25-set fixed, one slot, one clearly-signalled candidate, no weights, no
  re-scoring) is the shape the board facts ask for: the shipped-analog tie (0.514) and the
  never-transferred re-scorer weights were both *magnitude* bets; this is a *which-rows* bet.
- **Honest size estimate.** If a third of the SIM conditional transfers with a similar firing rate
  on present-truth rows (×0.61), the board effect is of order **+0.002 to +0.004** — the same
  league as the hedge's +0.0026, i.e. a ride-along on a re-submit made for another reason, not a
  reason to re-submit. This estimate is the weakest number in this report and is labeled as such.

## 8. Deployment

`analysis/deepseek/an_xmodel_cell.py` — a fail-closed cell placed **immediately before the ANALOG
cell** (so the deployment order of §6 holds). It reads only:

- `submission.csv` (the post-fusion list, in place when the cell runs), and
- `rank_rows.parquet` — the frozen run's DUMP_ROWS artifact, which carries `v_rank`; **requires
  `DUMP_ROWS=1` in the frozen pipeline CFG** (the same flag that produced this bench; defaults 0,
  costs seconds, writes one parquet).

Per molecule: pick = the `v_rank == 1` candidate; fire iff the pick exists, is inside the current
25, is not the current rank 1, and is not already at rank 2; then remove + insert at rank 2 (cap
25, set preserved). Guards: missing/stale `rank_rows.parquet` (>40 % mid mismatch) → no-op; pick
not in list → row untouched; per-row and global try/except → submission.csv unchanged; per-row
multiset check before writing; temp file + `os.replace`. Version `xmodel-1.0.0`.

Validation (`an_xmodel_celltest.py`): compiles; the cell's `_xm_insert_rank2` reproduces the bench
arm on **348/348** dumped lists with **0 mismatches** and the same 48 fired; unit tests cover
already-at-2, agreement, absent-pick, empty-list, and cap-25 semantics. No end-to-end Kaggle run
was possible offline.

## 9. What this does not establish

- The board's firing rate, the board's 87 %-conditional, and the post-overlay firing population:
  the cell acts on the *current* submission.csv (post-overlays), while the bench measured the rule
  on the frozen run's own final list; the firing set will shift by an unmeasured amount.
- Cold: the SIM has no cold split here (`an_hedge` skipped rebuilding cold instrument B for cost);
  the rule's gate sits on engine-1-vs-fusion disagreement, which exists warm and cold by
  construction, but the conditional is only measured warm.
- The DUMP_ROWS=1 dependency: if the frozen run cannot ship that flag, the cell no-ops by design
  and there is no second data source wired in.
- Composition with future overlay changes: §6's +0.0119 is measured against the *current* analog
  merge + hedge; changing their slots invalidates it.

## 10. Reproduce

```
py -3.14 -X utf8 analysis/deepseek/an_xmodel_build.py     (bench: 348 mols, family picks, twin check)
py -3.14 -X utf8 analysis/deepseek/an_xmodel_diag.py      (§2 tables, consensus, who-owns-rank-2)
py -3.14 -X utf8 analysis/deepseek/an_xmodel_sanity.py    (family-order MRR ladder, §mechanism)
py -3.14 -X utf8 analysis/deepseek/an_xmodel_arms.py      (§3 arms, split-half, CIs, anatomy)
py -3.14 -X utf8 analysis/deepseek/an_xmodel_compose.py   (§6 composition, an_hedge validation)
py -3.14 -X utf8 analysis/deepseek/an_xmodel_eyeball.py   (loss/win rows, per-row verification)
py -3.14 -X utf8 analysis/deepseek/an_xmodel_celltest.py  (cell: compile + 348/348 + unit tests)
```

Artifacts: `work/an_xmodel_bench.json`, `work/an_xmodel_arms.json`, `work/an_xmodel_compose.json`,
`an_xmodel_cell.py`. Files written only under `analysis/deepseek/`. No Kaggle, web, git push, or
submission. Paired bootstrap 95 % CI, 10,000 resamples, `numpy.random.default_rng(0)`, molecule-level.
