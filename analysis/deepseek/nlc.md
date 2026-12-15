# TASK_NLC — the NLC stage from the Family B notebooks

## VERDICT: GO (weak, tail-side, ~+0.004 expected)

NLC alone is **+0.0065 MRR** over the pop base and **+0.0045 stacked on the kz fusion** on the 394
MSG-truth-free bench molecules, with **zero rank-1 risk** (rank 1 is never moved when `NLC_RANK1=False`),
a 900 s self-cap, fail-closed error handling, and a verified one-change patch. It is a rule-based re-sort of
ranks 2–25 — the same *kind* of structural add-on that historically paid ~+0.004 on the board (VT, NPX,
E180X), not an offline-trained re-ranker (the kind that always lost). Cap the expectation at one molecule:
the bench's base list is the popularity prior, far weaker than the real 0.514 lists, so bench deltas are
upper bounds; the honest range is **+0.000…+0.004 board**.

---

## 1. NLC in 10 lines

1. **NLC = neutral-loss consistency** — a standalone cell in exp365 (c30) / exp367 (c24) / exp369 (c24),
   placed after E180X and before the VT tier, which stays last.
2. **Inputs:** the current `submission.csv` top-25 lists, `test.parquet` spectra (precursor, adduct, MS2
   peaks), and — only for the rank-1 rule — `frozen_candidate_evidence.parquet` (library_max) and
   `submission_pre_apex_extlib.csv` (did the external-library overlay set the leader).
3. **Per candidate, no loss table:** it finds the structure's labile bonds with RDKit (exocyclic O to an
   anomeric carbon → sugar loss as the anhydro unit; O to a carbonyl carbon → acyl ketene or free acid;
   O–S → SO₃; O–P → HPO₃/H₃PO₄; aromatic C–anomeric → C-glycoside cross-ring 120.042/90.032) and computes
   the exact neutral losses, plus sums of two losses from disjoint groups (≤12 groups/candidate).
4. **Per spectrum:** observed losses = precursor m/z − product m/z, kept when ≥75 Da and ≥2 % of the base
   peak; ammonium/formate adducts get NH₃/HCOOH shift variants.
5. **Diagnostic losses** = observed losses that ≥1 candidate of the list explains (tol 4 mDa / 8 ppm); a
   candidate's score = its share of the explained diagnostic intensity, averaged over the molecule's spectra.
6. Candidates that share their labile groups get identical scores, so only lists holding isomers with
   *different attachments* (O- vs C-glycoside, acyl position, sulfate/phosphate site) actually move.
7. **What it changes:** ranks 2–25 are re-sorted by `−ln(rank) + NLC_W · score` (stable); rank 1 stays.
8. **Rank-1 rule (`NLC_RANK1`, off in the measured config):** the leader explains ≤0.10 of the diagnostic
   intensity while a same-formula rank-2/3 explains ≥0.70, diagnostic peaks ≥0.15 of base, library_max < 0.90,
   extlib didn't set the leader → the two swap.
9. Knobs shipped: `NLC_ON=True, NLC_W=1.0`, `NLC_RANK1=True` (exp369) / `False` (exp365), `NLC_CAP_S=900`.
10. Nothing is added or dropped; any error raises in a commit run and keeps `submission.csv` in the scoring
    run (`submission_pre_nlc.csv` is kept for audit).

## 2. Measurement — NLC ALONE (rank 1 NOT locked), kz λ [0.5, 0.5], MSG-truth-free subset

`analysis/deepseek/p514_bench6.py` (the p514_bench5 bench: 1,387 isobench molecules, candidates = PubChem
tier by popularity, re-scorers GLACIER + the MetFrag-lite ICEBERG stand-in, `gl_fuse.rerank_multi` exactly;
NLC = the exp369/365 cell's own functions executed with `NLC_RANK1=False`). Subset: truth InChIKey-14 **not**
in `ext/massspecgym/MassSpecGym.tsv` (any fold) → **394 of 1,387 molecules**. Output:
`out_class3/nlc_bench.json`.

| arm | MRR@25 | rank-1 | fixed/broken rank-1 | Δ vs kz |
|---|---|---|---|---|
| pop base (no fusion, no NLC) | 0.4017 | 113 | — | −0.0275 |
| **kz [0.5, 0.5] (no NLC)** | **0.4292** | 116 | +4/−1 | — |
| NLC alone (W=1.0, rank1 free) | 0.4082 | 113 | +0/−0 | −0.0210 (but **+0.0065 vs pop base**) |
| **NLC → kz [0.5, 0.5]** (Family-B order) | **0.4337** | 116 | +4/−1 | **+0.0045** |
| NLC W=0.5 → kz [0.5, 0.5] | 0.4318 | 116 | +4/−1 | +0.0026 |

NLC fired (re-sorted ranks 2–25) on 88/394 molecules (22 %). Rank-1 counts are identical in every NLC arm —
the stage cannot touch rank 1 with `NLC_RANK1=False`, so it cannot break the one paid swap. Caveats: the
bench base is the popularity prior (re-sorting gains are over-rewards vs the real 0.514 lists), the ICEBERG
side is a stand-in, and the bench truths are library compounds, not dark NPs; the glycoside/acyl mechanism is
however exactly a natural-product mechanism, which is the population the test claims.

## 3. The exact one-change patch for `kaggle/p514-kz/casmi26-p514-kz.ipynb`

One replacement; `old` occurs **exactly once** in the notebook (verified: 1 in the whole text, 1 per-cell
sum; `out_class3/nlc_patch.json` holds both strings; `nlc_patch_check.py` re-verifies and compiles every
cell).

```
old (inside code cell 24, the VT tier cell, its first line):
# ===== VIRTUAL NATURAL-PRODUCT TIER (casmi26-vt0) =====

new:
<NLC stage cell, verbatim exp365 c30 — NLC_ON=True, NLC_W=1.0, NLC_RANK1=False (rank 1 NOT locked),
 the exact configuration measured above> + blank lines + the old line
```

The full `new` string (12,582 + 3 lines) is written verbatim to **`analysis/deepseek/nlc_patch_new.txt`**
and embedded in **`analysis/deepseek/out_class3/nlc_patch.json`** (`{"old": ..., "new": ...}`); it is
byte-identical to exp365's NLC cell except nothing — exp365 already ships `NLC_RANK1 = False`, so the patched
configuration and the measured configuration are the same file. Inserting it at the VT cell's first line puts
NLC after E180X and before the VT tier — its exact Family-B position (exp365 c30 / exp367+369 c24 sit between
the same two stages). Verified on the real notebook: the patched cell compiles and every code cell compiles.

Position why it is safe here: NLC only rewrites `submission.csv` before the VT cell reads it (VT and the
fusion cell then see the NLC order, as in Family B); it writes `submission_pre_nlc.csv` (a name nothing else
uses); `frozen_candidate_evidence.parquet` and `submission_pre_apex_extlib.csv` exist in kz and are read
only if present; with `NLC_RANK1=False` no assert can fire in the scoring rerun. Session budget: ≤900 s flat,
on top of VT's own NB_T0-clipped 6000 s and the fusion's clipped 2×1500 s.

## Files
- `analysis/deepseek/p514_bench6.py` — the measurement (arms above, MSG filter, NLC cell arithmetic reused verbatim).
- `analysis/deepseek/nlc_patch_check.py` — patch verification (uniqueness + compile).
- `analysis/deepseek/nlc_patch_new.txt` — the exact `new` string.
- `analysis/deepseek/out_class3/nlc_bench.json`, `nlc_patch.json` — raw outputs.
