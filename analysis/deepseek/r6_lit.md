NOTHING

# R6_LIT — five papers, five rank-1 rules

## Defaults rejected
- **Learned reranker** (MS-AGG analogue of `an_lit`/`an_xmodel`): no labels; `an_xmodel` audited as memorisation.
- **Fusion-λ / popularity / more-seeds arm**: 78-arm ledger flat (max one-knob +0.006); popularity promotion −0.064 on board.
- **GLACIER swap or fine-tune**: `an_swap` measured the GL swap inverted (−0.024…−0.027); fine-tunes closed.

## Instrument
`work/r1bench/bench_npc.json`, 1016 NP molecules. Composite `z(sc)+z(gl)+z(pop)` reproduces the judge (MRR@25 0.563 all, 0.650 GL-covered vs 0.649/0.663). Swap side = V10/V9/CP/V11 (`r5bench/pairs_npc.parquet`): 225 eligible, 73 blind+lib-guard, 383 four-of-four pairs; deployed rule fires 45, W1/L1; family oracle = one rescue (+0.0005). Every arm: same-grid, fit-selected jitter control, 120–200 draws.

## Ranked ideas
**1. FLARE — order swap challengers by peak↔atom alignment.** Plug-in `analysis/outside/p531s_decoded/cell_41.py:174-179`: rank four-of-four challengers by `frac_peaks_explained` excess over the leader (vendored V10 kernel `ext/…/magma_v2_kit.py`); 15 lines, CPU. Sign +: excess spots truth challengers (AUC 0.855 vs margin 0.236, 12/630). Measured +0.0004 fit / 0 test (W1/L1 = margin rule), jitter 0. Not closed: `ideas3_dsv4f` closed *adding* fragmentation to the composite, not reordering the swap; FLARE weights absent. Checks: portable; not-first; here: only alignment separates same-formula isomers.

**2. 2602.16507 — fingerprint-similarity band.** Plug-in `…/p531s_decoded/cell_41.py:155-157`: keep challengers with ECFP4-2048 Tanimoto(leader, challenger) in [σmin, σmax]; 10 lines, 0 GPU. Sign +. Measured fit +0.00094 (W1/L0, 20 fires), test 0, jitter 0 → no gain. Not closed: no graph edit/seed search (GEMS/graft), no fine-tune/backfill. Checks: portable; not-first; here: swap failures are far-in-fingerprint isomers.

**3. 2603.10950 — risk-controlled margin floor τ.** Plug-in `…/p531s_decoded/cell_41.py:159-163`: `if agreed < C2_TAU: continue` (2 lines, 0 GPU), `agreed` = min-margin over the 4 neural scorers. Sign + if the gap predicts correctness; measured no (margin AUC 0.236; fit-selected τ*=0): τ≥2 removes both events (13 fires, W0/L0), jitter 0. Not closed: unlike queued p531cf (leader softmax confidence) this floors the challenger margin. Checks: portable; first-choice; here: τ is the missing cap on a swap that already gates 4/4.

**4. 2611.40614 — predicted-fp channel in the composite.** Plug-in `analysis/outside/r1208b_casmi26-six-model-fusion-neural-rank1/cell_54_dec0.py:805-815`: add sanpier `neural_fp` to `_sdicts`/`_lams` with weight λ; 10 lines, 0 GPU. Sign + (paper 46.98% vs 35.94% Hit@1). Measured fit +0.0055, test −0.0022, jitter p90 +0.0008 → loses to jitter. Not closed: new orthogonal channel, not a re-weight of the six; no fine-tune/popularity. Checks: portable; first-choice; here: fp is the derived feature fixed fusion discards.

**5. 2606.19624 — spectral-support floor on rank 1.** Plug-in `…/cell_54_dec0.py:821-829` (after `_reord`): if the rank-1's z(ICE+GL+V10+V9+CP+V11) trails the runner-up by ε, swap 1-2; 8 lines, 0 GPU. Sign +, measured −: fit-selected ε=2.0 → 39 fires, W0/L21, −0.0135 fit / −0.0100 test; ε=0 → 605 fires, W37/L238; jitter −0.0105 → anti-predictive. Not closed: not popularity, no λ, no graph edit/fine-tune, not an `an_gate` arm. Checks: portable; not-first; here: rank 1 carries 0.44 of board MRR.

## Verdict
Nothing ships. The one working discriminator (FLARE alignment) sits on a family whose whole oracle is one bench rescue (+0.0005 ≈ 1 board flip); the one composite rule that looked positive offline (fp channel) loses to its jitter control. Buy evidence: price alignment and band on the board.
