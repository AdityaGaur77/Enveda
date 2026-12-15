DONE — 2026-12-06

# AN-LBMAP — our own leaderboard history as a measuring instrument

## Verdict

**The instrument cannot be built from disk, and the reason is exact, not vague.** Every submission-shaped CSV in
this repo — kernel-output downloads, klogs, and the local analysis reproductions alike — carries real ranked lists
for only **12 molecules** (the lexicographically first 12 mids, `m_005e53`…`m_06e13d`) and a single-candidate `CCO`
dummy for the other 388 rows. The real 400-row lists exist only inside Kaggle's scoring rerun and were never
downloaded (the `kernels output` downloads are the commit-smoke artifacts; HANDOFF's warning at line 1749 is
confirmed and here sharpened to an exact rule). So the pair data reduces to: **6 scored pairs, all inside one
notebook family, all confined to the same 12 smoke molecules — and those 12 are all nonweak.** The one group
where the board's only measured group-level win lives (weak, 270/400) is exactly the group the on-disk artifact
cannot see. No least squares was run, because the design matrix would have been fiction. What the audit does
deliver: a provenance-graded list inventory, the identifiability arithmetic (one pair, even with full lists,
resolves group effects no better than ±1 molecule), the two hybrid slots the task asks about are already spent
on the only two arms with measured standing (`p524` 59418717, `p524sp` 59418723, both PENDING), and a FINAL-pick
rule for the private board.

## Defaults rejected

Written before the audit, per the skill. The three approaches most people would try first:

1. **Grep `submission*.csv`, pair them with the API score list, fit group dummies by least squares.** This is the
   task's own step 1–3 read literally. Rejected after the md5 audit: 208 CSVs collapse to a handful of distinct
   lists, and every one of them is 12 real rows + 388 dummies. A regression whose rows are 97 % placeholder is
   not a weaker version of the analysis, it is a made-up one. What survives of this default is the pairing table
   below, reported with its blindness stated.
2. **Pull the missing kernel outputs with the Kaggle API to recover the real 0.509–0.524 lists.** Rejected on two
   facts: the task's budget of two API calls is spent (both on the submissions ledger, the only call with
   score-side information), and the artifact we would fetch is the wrong one — scored lists come from Kaggle's
   scoring rerun, which does not materialize as a downloadable kernel output; the stored output is the commit run
   that wrote the 12+388 scaffold in the first place. Past 429 behaviour (HANDOFF 11-08: rate-limited for hours
   after several `kernels output` calls) makes repeated fetching also operationally dead.
3. **Re-run the pipelines locally and treat the local full runs as the scored lists.** Rejected with evidence, not
   taste: the local harnesses (`analysis/probes`, `negmode`, `selfcal`, `uniqpost`) are *also* 12-real-row slices
   built on the same scaffold base (their `submission_before_*.csv` files carry the scaffold md5 `c31958906`).
   A genuine full local re-run would cost GPU hours per arm and still not be the scored artifact — budget-capped
   cells (analog caps, GLACIER `budget_s`) make run-to-run lists diverge.

Checks on what I did use. (a) The md5-cluster + first-12-mids rule is specific to this repo's scaffold
fingerprint and its smoke convention — it cannot be pasted into another project. (b) It is not the default move
(default pairs by filename). (c) It fits here because HANDOFF flagged scaffolds and every downstream number in
this report depends on knowing which rows were real.

## 1. What is actually on disk

Score side (both allowed API calls): `kaggle competitions submissions` returned 100 submissions 2026-10-21 →
12-06, **96 scored** (2 deliberate 0.000 probes). Pre-Oct-21 scores (v29…v66 era) live in `EXPERIMENTS.md`.
File: `analysis/deepseek/work/lbmap_submissions_all.csv`.

List side: 208 `submission*.csv` files found; after md5 dedup and the scaffold filter, **12 distinct real-looking
lists** remain, all sharing the same 12-real-row defect:

| list | score | provenance | trust |
|---|---|---|---|
| `work/klogs/casmi26-nn480-v2np/submission.csv` | **0.481** (58122870) | klog download of the scored kernel's commit output | medium — commit artifact, scored rerun differed by whatever the 388 rows really were |
| `kaggle/nn480-ctrl/out/submission.csv` | **0.474** (58064731) | kernel output download | medium, same caveat |
| `…/submission_baseline0465.csv` | 0.465 label | kernel-saved reference list; label = the public v4g base score, not our submission | low-medium |
| `…/submission_public0466.csv` (+ rrk copy, same size, different md5, top-5 differs on 1 mid) | 0.466 label | same | low-medium |
| `…/submission_reference.csv`, `e004`, `e006`, `control_V2` | none | kernel-saved probes; `reference`/`e004` differ from `baseline0465` by **one row** (a 12↔17 swap on `m_06e13d`), `e006` is an md5 twin of `baseline0465` | unscored |
| `branch_p540/kout_rrk/submission_orig.csv` | = v2np | md5-identical to the klog v2np file | cross-check, not new data |
| `work/out_base_v29/submission.csv` | 0.411 (EXPERIMENTS L7-8, CPU) | October era | same 12-row defect |
| `work/sub_casmi26-v52-frag10/submission.csv` | **0.445** (EXPERIMENTS L142) | October era | same 12-row defect |
| `work/sub_casmi26-v54-check`, `work/phys_smoke` | none | check/smoke runs | unscored |
| everything else (p487_out, kernel_out_v*, kout_oz500*, p514/p521/p524 era) | — | pure scaffolds, md5 `c31958906…` | unusable |

The scaffold rule, verified two ways: every pair of files agrees on 388 rows (single `CCO`) and disagrees only on
the first 12 mids in sort order; and the 13th mid (`m_06f339`) is the first identical one. 0 of 400 rows in any
file match the older `CO;CCO;CCCO;…` alphabet — the scaffold format changed; line 1749's description is the
older format.

Molecule metadata used throughout (`lbmap_meta.json`): polarity from `data/test.parquet` (276/400 pos-only),
mass from the decoy annotations (`work/validation_intel/visible_test_truth.parquet`, RDKit unavailable here so
precursor mz 250–384 Da is used for the 12), `library_max` from `branch_p540/kout_rrk/frozen_candidate_evidence.parquet`.
Weak mask reproduced: **270/400** = 276 pos-only − 6 pos-only mids with `library_max ≥ 0.825` — matches the 0.524
author's 270/400. Caveat: this parquet's `library_max` is ≈0 for 75 % of mids (the decoy effect, HANDOFF 11-28),
and the p524 gate's third condition (extlib stage left rank 1 alone) is not checkable on disk at all; the weak
mask here is effectively "pos-only minus 6", which is why it still lands on 270.

## 2. The pair instrument on what survives

Six pairs have both a score and an observed diff-set (all diffs confined to the 12 real rows):

| pair | ΔLB | rank-1 changed | top-5 changed | top-25 set changed |
|---|---|---|---|---|
| baseline0465 → public0466 | −0.001 | 0/12 | 8/12 | 0/12 |
| baseline0465 → ctrl | −0.009 | 0/12 | 12/12 | 0/12 |
| baseline0465 → v2np | −0.016 | 0/12 | 12/12 | 0/12 |
| public0466 → ctrl | −0.008 | 0/12 | 10/12 | 0/12 |
| public0466 → v2np | −0.015 | 0/12 | 12/12 | 0/12 |
| ctrl → v2np | −0.007 | 0/12 | 12/12 | 0/12 |

Three facts, all negative for the instrument. **(a) The deltas are the label arithmetic.** Every ΔLB above equals
the difference of the printed scores; the pairs add zero score-side information — the labels are the scores. The
only thing a pair could add is its diff-set, and the observed diff-set is the 12-row slice. **(b) Rank 1 never
moves inside this family** (0/12 on every pair): the nn480 knobs (NP_W, ctrl-scorer, neural weights) are rank-2+
effects on every real row we have. **(c) The 12 real rows are all nonweak** (6 pos-only `[M+H]+`, 6 multi-mode;
mz 250–384; the 6 pos-only ones carry `library_max = 1.0`). The instrument is structurally blind to the weak
group, the only group with a measured board-level result.

Corroborating point from the local harnesses: the negmode on/off pair — a knob that actually scored on the board
(0.509, a tie) — changes **0 of 400 rows** in the local run. One no-op knob → one tie on the board: the
instrument's logic is sound; it is the artifacts that are missing.

## 3. Identifiability — why no least squares was run

The pair equation is `N·Δ = Σ_{m∈D∩P} δ_m`, with N ≈ 125–130 public mols, P the unknown public mask (unknown
which ~125 of the 400), D the differing set, δ_m the per-molecule RR change. Three layers of failure:

1. **D is unknown beyond 12 mids.** The scored lists differ wherever their 388 unseen rows differ; the ctrl→v2np
   ΔLB of −0.007 is carried by an unknown subset of an unknown D. The observed 12-row diffs are a lower bound
   with no gap bound.
2. **Even with full lists, one pair is mask-noise limited.** |D∩P| is hypergeometric: for a knob-sized
   D (|D|=30), E[|D∩P|] = 9.4 with sd 2.5 molecules — at mean |δ| ≈ 0.3 RR that is ±0.006 LB of pure
   which-molecules-are-public noise, larger than every within-family delta we have (max 0.016). To resolve one
   group effect of 1 molecule (+0.004) at 2σ you need pairs differing on ~3 molecules — i.e. deliberate rank-1↔2
   probes, and rank-1 rules are DEAD (`an_gold`: public rank-1 arms −0.004…+0.004; `an_swap`: the GLACIER swap
   family loses W8/L43 on clean molecules).
3. **Probes below rank 1 are unreadable anyway.** The on-disk 1-row probe (baseline0465 vs reference, a 12↔17
   swap) is worth ±0.0245 RR = **±0.0002 LB if the mid is public** — below the board's 0.001 print granularity.
   Only rank-1↔2 edits are readable (±0.5 RR → ±0.004), and those are the dead family.

Group coverage compounds all three: the only observable diffs sit in one group (nonweak), so the design matrix
would have rank ≤ 1 regardless of estimator. **Identifiability verdict: zero group effects are estimable from
on-disk data; not "weakly", structurally.** Recovering the instrument would take ~30–60 scored pairs whose
diff-sets are small (≤10 mids), disjoint across pairs, and span every group — one submission slot each, i.e. a
campaign this task's budget and the DEAD list both forbid.

## 4. Group-level hybrids (task step 4)

**The two hybrid slots are already spent, on the only two arms with any measured standing.** This analysis adds
no third, because it has no evidence for one — and the DEAD list (rank-1 swap/gate rules, GLACIER swaps, fusion
weights, library/analog) removes every rule family that could generate a new group-level diff-set cheaply.

- **H1 = p524** (submitted 59418717, PENDING): p521 + whole-list restore of the pre-overlay snapshot on the weak
  group (270/400 rows). Expected public **+0.003** (the author's own board ledger; ≈1 molecule on ~125).
  Private risk: the mechanism pays only where truths are absent from the lists (~39 % of the board, `an_gold`);
  on present-truth molecules the same undo loses −0.07 MRR on the clean judge (`an_gate`, public gate arm
  −0.0726 test-half). If the private 275 has a lower absent share than the public 125, the +0.003 shrinks or
  inverts. Counterweight: p524 also hedges the fusion-leak exposure — the ICE+GL rerank's unseen-molecule value
  is unproven (`an_swap`: GLACIER-preferring moves lose −0.025 dMRR on 1,016 MSG-free mols; `antigravity_check`:
  the +0.147 fair-sim number was train-fold memory), and p524 removes that rerank on 270/400 rows.
- **H2 = p524sp** (submitted 59418723, PENDING): p524 + the Spectral Parallax cell — weak rows only, inserts at
  ranks 2–5, never rank 1 (assert in cell), candidates from the analog/VT channel. Expected public
  **−0.004…+0.004** (`an_stack524`'s arithmetic: displacement cost ~1e-5 per insert, upside = the channel's hit
  rate, the author's ungated fill arms lost 0.003–0.004). Private risk: it is the analog channel, which the
  cold-library discount prices at +0.0178 warm→cold (`an_mix`) — modest upside, near-zero downside, but note
  **p524sp ≈ p524 on ~99 % of rows** (write-sets differ only on weak∩mass∩≤240 rows), so the two pending
  submissions are nearly one measurement, not two.

A note the instrument would have answered and cannot: the actual row-level size of p521↔p524 (how many of the 270
weak rows the overlay/AN2/ICE+GL really moved) is unmeasured — the author's smoke audit printed `changed: 0`
with no artifact behind it (`an_stack524` §"What I could not measure"). Our only FINAL-relevant group axis has an
unknown effect size on the public board itself.

## 5. FINAL picks for the private board (task step 5)

Decision rule, not a blind pick — both pending scores should exist before the lock (5 slots/day, merge 12-07,
deadline 12-14):

1. **Slot 1 = the best-scoring of {p521 (0.521 measured), p524, p524sp} once the pendings land.** If p524 ≥ 0.522
   it takes the slot; if it lands ≤ 0.521 the STRAT undo is refuted on the public board and p521 stays.
2. **Slot 2 = p521**, unless it is already slot 1 — then the best-scoring *write-set-distant* arm (p524sp if it
   outran p524, else p514-kz 0.514).
3. **Never pair p524 with p524sp.** Their lists are ~99 % identical; on the private board that is one bet
   recorded twice, and it forfeits the only real hedge in the 0.52x lineage.

Why p521 earns a FINAL slot at 0.521 against a pending 0.524: the 0.003 edge is ~1 public molecule, inside the
±0.016 third-party repeat noise, and it is exactly the edge that the absent-share argument (§4) says may not
transfer to the private 275. p521 is the measured artifact with 91 teams on it; p524 is a one-group bet on top of
it. Holding both is the only pair in the family whose write-sets differ on 270 whole rows — the largest
private-board hedge available without new submissions. No FINAL choice reaches gold 0.535 (~3 rank-1 flips,
`an_gold`); the picks are about not giving back the board we have.

## 6. What this does not establish

- Which ~125 of the 400 molecules are public, or any per-molecule truth. Nothing in this report touches the
  public mask.
- The real 400-row content of any scored submission, including p521/p524. The scores are exact; the lists behind
  them are not on disk.
- The weak group's true size or the extlib-left-rank-1 condition's binding (not checkable on disk; the 270 is
  reproduced under a pos-only-minus-6 approximation).
- Any group-level effect, polarity/adduct/mass included: the pair data covers 12 nonweak mids only.
- Anything about GLACIER beyond what `an_swap`/`antigravity_check` already established (both API calls were spent
  on the submissions ledger; bench_npc was not re-touched).

## 7. Reproduce

```
py -3.11 -X utf8 analysis/deepseek/lbmap_inv.py      # all 208 submission*.csv: rows, md5, scaffold screen -> work/lbmap_inv.txt
py -3.11 -X utf8 analysis/deepseek/lbmap_main.py     # metadata + list load + pair diffs -> work/lbmap_meta.json, lbmap_pairs.json, lbmap_diffs.csv
py -3.11 -X utf8 analysis/deepseek/lbmap_struct.py   # 12-real-row / 388-dummy structure proof
py -3.11 -X utf8 analysis/deepseek/lbmap_struct2.py  # which 12 mids; the 1-row probe pair; shared-row dump
py -3.11 -X utf8 analysis/deepseek/lbmap_final.py    # weak mask 270/400, smoke-12 composition, family cross-tabs, mask-noise arithmetic
py -3.11 -X utf8 analysis/deepseek/lbmap_count.py    # 100 API rows, 96 scored
```

Kaggle API: exactly two calls, both `competitions submissions` (page 50, then page-size 100) →
`work/lbmap_submissions{,_all}.csv`. No `kernels output`, no pushes, no submits.
