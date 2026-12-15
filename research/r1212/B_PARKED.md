# B_PARKED — 3 parked ideas re-checked on p531r2b (0.535), 2026-12-11 (restored: B_FOR_MAIN.md was overwritten by a parallel session)

Verdicts: **1 N1C knobs = NO-GO** | **2 ns = NO-GO (already on the board: -0.004)** | **3 neg-mode MetFrag = NO-GO (already in the base)**
Scripts: research/r1212/ (n1c_sweep.py + n1c_sweep_*.json, ns_off.py, ns_delta.py, neg_only.py). No push, no submit, kaggle/ untouched.

## 1. N1C TAU / LAM -> NO-GO
R6 linked non-example bench (1,236 isobench lists), N1C modelled as research/r1211/r6/der2.py. Units vs no N1C; delta vs shipped .6/.35.
| TAU / LAM | mix (delta) | glacier_ft2 | metfrag (weak order) | rank-1 changes (mix) |
|---|---|---|---|---|
| .5 / .35 | +0.6 (-2.4) | +0.2 (+0.4) | +2.8 (-1.3) | 18 |
| .6 / .35 shipped | +3.0 | -0.2 | +4.1 | 9 |
| .6 / .5 | +2.8 (-0.2) | -0.5 (-0.2) | +7.0 (+2.9) | 22 |
| .6 / .7 | +4.3 (+1.3) | +1.3 (+1.5, halves +2.05/-0.58) | +7.2 (+3.1) | 43 |
| .7 / .35 | +1.1 (-1.9) | -1.1 (-0.9) | +2.9 (-1.2) | 9 |
TAU .5 and .7 lose on strong orders. LAM up pays only on weak orders, and 5x the rank-1 moves; shuffled links at LAM .7 cost -50 units. Size ~+0.0003..0.001. Keep .6/.35.

## 2. ns (arm a 3-of-4 + cap 40) -> NO-GO
Board fact: banany338 "CASMI26 0.532 explained" version table: v3 (3-of-4, cap 15) 0.531 = tie; v6 (3-of-4 + cap 40 = our p531ns) **0.527 (-0.004)**.
Off-example (ns_delta.py, r5/r8, 40 noise seeds): extra 3/4 fires rescue 2.5 / break 3.0 at a=1.0, halves -0.08/+0.91; gain shrinks with leader strength.
Cell detail: 3/4 mode sorts by the 2nd-smallest gap, so 3/4 fires jump ahead of 4/4 fires under the cap.

## 3. Negative-mode MetFrag for neg-only molecules -> NO-GO
- Already in the base: p531r2b cell 9 MetFrag-lite scores all spectra with negative carriers ([M-H]-, formate); its rank-1 rule and adjacent swaps act on neg-only lists.
- Board: the 11-08 soft form ran 11-28 (p28negmode 0.509 = base tie, rank1_changed 0).
- neg_only.py (216 hardbench neg-only, non-example; OLD Nov base): soft w.5 +14.9 units vs permuted p95 -9.0; sharp swap (margin > 1) 10 fires 10/0 -> ~1 hidden fire. Signal real but already used.

## 4. Extra checks this round (12-11)
- Learned ranker (MS-AGG idea) on r5 clean + r8 lists with truth (n=71): with pop features 0.646 vs fixed+pop 0.649; WITHOUT pop 0.515-0.522 vs fixed 0.557. The lift is all popularity (lost on the board). NO-GO. research/r1212/lr_rank*.py/.json
- Enveda timsTOF train (1.15M spectra): stated adduct fits the true formula within 4.7 ppm for 99.9%, none > 10 ppm (adduct_check.py). Mislabelled adducts are not a whole-list error source there; a > 5 ppm penalty is safe but small (5/22 sim wrong-formula leaders are > 9 ppm off the truth).
- Deep-research report: research/r1212/reports/CASMI26 score raising methods.md (notes in research_notes/).
