NO-GO

R13_FX — failure anatomy → one fixable bucket → one board probe. Bench: 195 leak-free NP molecules, old-pipeline
(v69-fair) top-25 lists with per-member V-scores (`work/web1208_v69_*`), query spectra (`web1208_np_spectra.parquet`),
COCONUT same-formula pools (`web1208_np_scores.pkl`), library_max joined from `work/out_v69-fair{0,1,2}/rank_rows.parquet`
by InChIKey14 (45/195 lists ≥ 0.825). Bench MRR@25 0.6151; total loss 75.05 MRR-points.

## Defaults rejected

1. **Chasing the absent-truth buckets (d/e/f).** The obvious target — 39% of the hidden-test loss budget is absent
   truths — is empty here: (e) and (f) hold 0 molecules, (d) holds 2 (1% of loss), and every change type that could
   address them (rank 2-5 inserts, new candidate sources, popularity/NP-membership priors) already lost on the board.
   Not pursuable. (The COCONUT-demote variant of (d) is double-excluded: 195/195 bench truths are pool members by
   construction, the sim artifact already flagged when p531nl was demoted to CPU-only.)
2. **Challenger = the scorers' max-margin same-formula isomer** (the shipped c2 pick in cell_41). The bench shows this
   is the worst target in its own fire universe (below). The anatomy points at a different target: the pipeline's rank-2.
3. **Positive-mode gate** — the fit half's raw winner (+0.0300 vs +0.0250). Demoted by preregistered tie-break: the
   board already punished exactly this direction (p531pos, swap restricted to positive lists, −0.004), and the fit
   difference is one break out of n=3. Frozen rule keeps the shipped pipeline's lib guard 0.825 instead.
4. **Rescoring/reweighting ranks 2-25 with the V-scorers** (T7, already NO-GO: KEEP1 rerank 0.522 vs 0.615) and the
   3-cycle extension of the swap (moves rank 3 — outside the safest change class; priced below for the record).

## 1. Bucket table (count + MRR lost)

| bucket | n | MRR in bucket | MRR lost | share of loss |
|---|---|---|---|---|
| (a) truth rank 1 | 76 | 1.000 | 0 | 0 |
| (b) truth rank 2-5 | 103 | 0.413 | 60.43 | **80.5%** |
| (c) truth rank 6-25 | 14 | 0.099 | 12.62 | 16.8% |
| (d) absent, leader same formula as truth | 2 | 0.000 | 2.00 | 2.7% |
| (e) absent, leader formula wrong, truth mass-reachable | 0 | — | 0 | 0 |
| (f) absent, truth not in COCONUT | 0 | — | 0 | 0 |

Rank-2 alone holds 59 of the 103 bucket-(b) molecules (29 @3, 8 @4, 7 @5). Both absent molecules
(JUVIOZPCNVVQFO, LLQCRTZROWMVOL) have same-formula leaders and are in COCONUT → (d); the mass-reachability scan
(10 adducts × observed precursors, 5 ppm) leaves nothing for (e)/(f). Bucket (b) is the fixable one: it is reachable
by the one change type with a winning board record (rank-1 swap), while (c) needs deep recall and (d) needs inserts.

## 2. Separating signals (AUC bucket-vs-rest; 200-shuffle p95 in brackets)

Strong (outside shuffle control):
- Leader-vs-rank2 z-margins, all four neural scorers: (a) AUC 0.62-0.68 [0.56-0.57]; (b) inverted, 0.34-0.40 [0.56-0.57].
  The margins carry the bucket-(b) signal — this is the swap rule's raw material. Leader z1_v10: 0.701 (a) / 0.378 (b).
- (c): precursor mass 0.703 [0.64] and scorer argmax disagreement 0.652 [0.58] (heavier, noisier queries fail deeper);
  n=14, weak.

Inside shuffle noise (checked, rejected):
- **Formula ppm does not separate** (lead_ppm 0.55 (a) / 0.46 (b); truth_ppm 0.58 / 0.44, at/below p95): the lists are
  mass-windowed, consistent with ADDUCT1 (wrong-formula rank-1 ≈ 2% of rank-1 errors). No mass-lock to add here —
  cell 26's v8 mass rule and e160's mass_score already own it.
- **library_max does not separate** any bucket (0.44-0.55); it stays only as the shipped safety guard.
- Adduct/polarity associations are real but small-n: [M+NH4]+ primary lists land in (b) 14/22 times (vs 4/76 in (a)),
  pol=both lists 62/101 in (b); n_spec AUC 0.583. Not deployable at these n, and the board already priced the
  positive-only cut of this family (p531pos −0.004).

## 3. The rule and its pricing

**Mechanism found in the fire universe.** Fire4 = a same-formula, different-key challenger beats the leader in ALL of
V10/V9/CP/V11: 80 lists (22 truth@1, 52 truth@2-5, 6 truth@6-25). In those 52, the truth sits at **rank 2 in 36** —
but the max-margin challenger pick (what c2 ships) is the truth only 8/52. Over all 80 fires the shipped pick scores
**−0.068** MRR (fit −0.110): rescues 9, breaks 22, and a broken leader is demoted to rank 9.1 on average (the
max-margin isomer tends to sit deep). The scorers know *when* the leader is weak, not *which* isomer is
right; the list's rank-2 slot embeds the evidence (library/analog/vote) the four z-scores lack.

**R\* (frozen): swap rank1 ↔ rank2 when V10, V9, CP, V11 ALL z-prefer rank-2 (min margin > 0), lib_max < 0.825.**
md5 50/50 split; grid (voter set × gate) selected on the fit half only; test half frozen.

| variant | fires | resc | brk | dMRR all | fit | test | 200-seed CI | jitter-A p95 | CI>p95 |
|---|---|---|---|---|---|---|---|---|---|
| R* 4-neural, no gate | 24 | 16 | 3 | +0.0333 | +0.0250 | +0.0421 | [+0.0157, +0.0738] | +0.0211 | no |
| **R* 4-neural + lib guard (FROZEN)** | 21 | 14 | 3 | +0.0282 | +0.0250 | **+0.0316** | [+0.0053, +0.0632] | +0.0158 | **no** |
| R* 4-neural + pos-primary | 22 | 16 | 1 | +0.0385 | +0.0300 | +0.0474 | [+0.0211, +0.0791] | +0.0211 | no (tie) |
| R* 4-neural + lib+pos | 19 | 14 | 1 | +0.0333 | +0.0300 | +0.0368 | [+0.0158, +0.0684] | +0.0211 | no |
| R* 5-with-san (± lib) | 15/13 | 9/8 | 2/2 | +0.0180/+0.0154 | +0.0050 | +0.0316/+0.0263 | [+0.0053, …] | +0.0211 | no |
| 3-cycle (lib guard) | 21 | 14+4@r3 | 3 | +0.0291 | +0.0267 | +0.0316 | [+0.0035, +0.0650] | +0.0158 | no |

Frozen-rule fires: 12 fit (7 rescues, 2 breaks, 3 no-ops) / 9 test (7 rescues, 1 break, 1 no-op); no-ops are truth@3
lists the 1↔2 swap cannot move. P(test gain > 0) = 1.00 over 200 bootstraps.

Controls (task + SKILL_RULE):
- **Jitter-A** (same fire count, random lists, 1↔2, 200 draws): mean −0.0014, p95 +0.0158, max +0.0316.
- **Jitter-B** (SKILL shape: per-member score jitter, λ = 0.2 selected on the fit half to match the frozen fit fire
  count, 200 draws, frozen rule rerun): mean +0.0103, p95 +0.0263, max +0.0368. The rule's test mean beats it
  (+0.0316; P(control ≥ rule) = 0.015) — but the **CI lower bound (+0.0053) is below both p95s.**
- Rule-shaped control, same 21 fires: shipped c2 max-margin pick +0.0013 (fit −0.0032) vs rank-2 +0.0282 — the target
  choice alone is +0.027. e160-blind z-sum argmax pick on the same fires: +0.0099 (9 rescues) — between the two.
- Marginal over the shipped board arm (c2 cap15+guard, which the bench prices at −0.0191): c2cap then R* = +0.0117
  all / +0.0290 test.

## 4. Verdict

**NO-GO.** The gate says GO only if the held-out-half gain CI is above the jitter p95; every variant fails (CI lower
+0.005..+0.021 vs p95 +0.016..+0.026; the fit-half winner ties its p95 exactly at the 1/190 discretization). The
effect is real by mean-vs-p95 (p ≈ 0.015) and consistent across halves, but with 9 test-half fires the CI cannot sit
above a p95 that itself corresponds to 3-5 lucky net fixes. Given three wrong offline judges and ~10 board slots,
this arm does not get a slot from this analysis.

Scale check (why it hurts to drop): 14 rescues − 3 breaks = +11 net fixes on 195 molecules; if the public half
behaved like this bench, ≈ +0.018-0.028 — above the +0.015 gap. That is precisely the shape of number the record says
not to trust without the CI.

What would flip the verdict: a bench with per-member z-scores from an actual p531s run (production lists differ from
the v69-fair shipped order: FC writes rank 1, e160 fuses ranks 2-25) and/or the 39 non-np-example v69-fair molecules
scored, enough to put ~30+ fires in each half. The like-for-like comparison (same fires, c2 pick vs rank-2 target,
+0.027 apart) is the cleanest offline evidence this repo has produced for a rank-1 change; it is reported here so it
can be re-gated on such a bench rather than re-derived.

Deployable form (if ever promoted): a one-line variant of `analysis/outside/p531s_decoded/cell_41.py`
(`_c2_neural`): challenger := L[1] (the list's rank-2) instead of the max-min-margin isomer; fire when all four
neural z-scores of rank-2 are strictly above the leader's. Reads exactly what cell_41 reads: `submission.csv` lists,
`_C2_E160_STATE['_v10_out','_v9_out','_cp_out','_v11_out']`, `frozen_candidate_evidence.parquet` library_max +
`LIB_MAX` (guard 0.825), RDKit tautomer-canonicalised InChIKey14 (`key(rank2) != key(leader)`, rank-2 ∉
{'', 'C', 'CC', 'CCC'}), and keeps the arm-a gate (ICE-blind), cap (30; p531c30 showed cap 30 neutral), time guards
and commit asserts (member multiset unchanged; any failure leaves submission.csv byte-identical).

Files: `analysis/deepseek/r13_fx.py` (buckets + AUC), `r13_fx2.py` (fire anatomy), `r13_fx3.py` (pricing + controls),
`r13_fx4.py` (score-jitter control), `r13_fx5.py` (verification: c2 breakdown, z-sum on frozen set);
`work/r13_feats.parquet`, `work/r13_fires.parquet`, `work/r13_price.json`.
No kaggle/ or HANDOFF.md writes; nothing pushed or submitted.
