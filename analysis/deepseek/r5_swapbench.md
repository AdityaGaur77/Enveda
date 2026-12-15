PENDING

# R5_SWAPBENCH — offline bench for the p531s neural rank-1 swap (V10/V9/CP/V11)

## Defaults rejected

1. **Price the arms on the v69-fair judge only.** It is the ready-made judged list (sub_rank, gl, ice, lib_max per candidate — zero new compute), and the obvious first pick. Rejected as primary because the brief's own board evidence says the judge failed to predict the popularity sign that bench_npc caught, and 234 molecules give a fire count too small to price caps. It stays as the secondary instrument, exactly as the task assigns it.
2. **Rebuild p531s pipeline lists on the bench** (re-run sanpier/e160 per bench molecule so "leader" is a genuine p531s list). Rejected: bench_npc molecules are MassSpecGym-train-free holdouts with no p531s outputs; rebuilding that stack is days of GPU work, and the project already trusts a HANDOFF-cited bench composite (z(sc)+z(gl)+z(pop), MRR 0.649 stock / 0.662 ftA on the GL-covered 655) that an_swap and ideas3 used. Comparability with those decisions beats faux fidelity.
3. **Thin the scorer work to make CPU fast** (1 seed per model, score only leader+top-5 rivals, subsample molecules). Rejected: fires are decided by all-4 raw comparisons over the whole top-25 and margins come from z over the full list; thinning changes the fire set itself. Compromise chosen instead: verbatim port of the e160 scoring cells (2-seed V10, 1-seed V9, CP with the xinst backbone, 2-ckpt V11), full top-25 scoring on all 1,016 molecules, resumable, run in background; per-scorer timings from a smoke set reported before the long run.

Deviations forced by facts (documented, not chosen):
- bench_npc has no ICEBERG scores (an_swap measured this) and the judge has ICE on only 6/234 molecules. The 6/6 arm is therefore measured two-stage: the 4 scorers + GL everywhere first, then ICEBERG (local CPU runner from ext/ahmedberatozer__casmi26-iceberg) invoked only on GL-covered 4/4-fire molecules; molecules ICE never scores stay in the GL-only population, exactly as the deployed `has_i` flag behaves.
- "ICE/GL-covered vs ICE-blind" on bench_npc is therefore GL-presence (655/1,016 stock) until the ICE stage lands; the judge split uses its real ice column where it exists.

## Protocol (frozen before scores were read)

- Bench: work/r1bench/bench_npc.json, 1,016 molecules, truth + same-formula rivals (all rivals same-formula by construction), 1-4 spectra each. Truth = the flagged candidate (the truth_smiles text never matches; caught by an MRR sanity check).
- Baseline composite (defines leader + top-25): z(sc) + 1.0*z(gl_stock) + 1.0*z(pop) per molecule over all candidates, missing signal -> z 0 (an_swap semantics, ties by smiles). sc = scores_neural_best_validation_model_npc.json index 0 keyed by candidate InChIKey14; pop = bench cands' pop. Validated: 0.65045 stock-covered vs 0.649 published.
- Swap machinery: verbatim port of p531s cell_41 (_c2_z ddof-0 over the top-25, unscored -> NaN; raw 4/4 gate on V10/V9/CP/V11; challenger needs a different metric key = tautomer-canonical InChIKey14; leader not in _C2_BAD; arm-a margin = min_k z_k(c)-z_k(lead) over the 4 z-diffs; fused tie-break with e160 lams .48/.22/.16/.14 blind, .34/.26/.14/.14/.12 GL-only; fire ordering (-margin, -fused, mid) then cap).
- n_agree counts how many of the 4 scorers' RAW scores prefer the challenger (the 3-of-4 gate uses >=3 and margins over the agreeing subset only).
- dMRR denominator = all 1,016 molecules for every arm (the board's denominator is fixed; one W = +0.5/1016, one L = -0.5/1016 on bench-scale; the board flips are ~4x larger because 400 molecules).
- Fits/tests: md5(mid) parity halves (322 fit / 333 test of the GL-covered 655, analogous split over the full bench); every arm reports fires, W/L, precision, fit dMRR, test dMRR with paired bootstrap 95% CI (10k, rng(0)); jitter control = 120 draws of 2% within-molecule raw-score jitter re-running the whole arm grid per draw, fit-selected within each arm family, reported as jitter median + p90 of test dMRR.
- Secondary: v69-fair judge (234 mols, 119 with local spectra): its own shipped list (sub_rank) defines leader/top-25; GL/ICE/lib_max come from the judge's real columns; the 4 scorers run on its candidates from work/msgpt/sim{0,1,2}_test.parquet.

## Setup facts

- Datasets (task's four + two dependencies, none near the 3 GB skip line): jnliang/casmi26-scorer-v7-crossphys 2.3 MB,
  -v9-fwdfrag 40.5 MB, -v10-fwdfrag 74.7 MB, -v11-isomercross 43.4 MB, -v7-xinst 47.9 MB (the CP backbone
  v7_g_xinst_final/final_model.pt lives there, plus the shared magma_v2/v6_phys kits), -scorers-training-code 0.18 MB
  (reference only). None were already under ext/ or work/. Downloaded to ext/jnliang__<slug>/, v9's zip arrived with a
  size-mismatch warning but its final_v9_fwdfrag.pt loads strict and scores finite.
- Env: local Python 3.14.7, torch 2.12.0+cpu, rdkit 2026.03.3, numpy 2.5.2. The e160 scoring cells were ported verbatim
  (steps 3A-3D) with the notebook's sys.path order; the one deviation that mattered: the notebook wraps inference in
  torch.inference_mode(), the first port dropped it (grad-tracking crash) — fixed and smoke-verified.
- bench_npc.json: 1,016 molecules, cands[0] flagged truth (truth_smiles text does NOT match candidate strings —
  truth = the flag), all rivals same-formula, 1-4 spectra, md5-half population 322/333.

## Scorer cost (measured)

- Smoke (1 spectrum, 25 candidates): V10 1.9 s, V9 0.7 s, CP 0.15 s, V11 0.4 s = 3.1 s/molecule.
- Full bench run (mixed 1-4 spectra, 6 torch threads on a machine shared with sibling agents): 7.96 s/molecule
  (v10 4.02 + v9 1.62 + cp 0.72 + v11 1.59) → ~2.2 h for all 1,016 molecules, resumable JSON.
- Judge (v69-fair, secondary): 234 molecules, only ~119 have local spectra (work/msgpt/sim{0,1,2}_test.parquet);
  scored after the bench run on the same port.

## Baseline composite (validated)

z(sc) + 1.0*z(gl_stock) + 1.0*z(pop) per molecule, ties by smiles: stock-covered-655 MRR@25 = 0.65045 (an_swap
published 0.649; ideas3 0.66238 was the ftA composite — different signal mix, not reproduced here). all-1016 = 0.56316.
Neural (sc) vectors are keyed by candidate InChIKey14, not SMILES; the tautomer-canonical key cache (27,634 SMILES)
is analysis/deepseek/r5bench/keys_cache.json.

## Measurement: 4/4 unanimity — challenger vs leader

(to fill)

## Arm table vs the shipped rule (cap 15, 4/4, guard 0.825, blind-only)

(to fill)

## Recommendation

(to fill)
