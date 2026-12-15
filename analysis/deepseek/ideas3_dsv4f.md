# IDEAS3-dsv4f — five kinds; the cheap forward-physics kill

## Defaults rejected

1. **The popularity prior, including its mirror.** Promoting popular isomers scored 0.460; demoting them is the same bet reversed, and bench_npc cannot price rarity (truth `pop` median 2.19 vs rival 1.19).
2. **A bigger reranker or another fusion lambda.** The 78-arm ledger is flat at ±0.006 and offline→board transfer is ~2 %; bench_npc is the only clean instrument left.
3. **Off-the-shelf SIRIUS/CSI:FingerID.** The obvious tool for T1 errors, but Java, its own learned models, and untestable here. I tested the assumption under it instead.
4. **Pool/library/analog growth and peak-level rules.** `an_pool/cold/mix/gen`, `an_frag`, diagnostic ions, CE paths: closed.

## Five ideas, different in kind

1. **Candidate fragmentation (physics).** 54/75 judge errors are same-formula connectivity isomers and 34/34 pairs have identical composition-level peak explanation; only which bonds exist is untested. Cheapest: SMILES + spectrum, no training. *Tested.*
2. **Bit-level predicted fingerprint (CSI-lite).** The deployed `fp` head is one cosine over 2048 bits, so the few ring-substitution bits that separate positional isomers are washed out; predict bits, score candidates on candidate-set IDF. 4–6 h.
3. **De novo generation then formula match (MS-BART/FRIGID).** The only family that reaches the 40–45 % absent bucket; hidden truths are often rare isomers, so no library anchor. GPU + weights.
4. **Run-level congener prior.** The test ships 1213 spectra in sample batches; congeners share a scaffold, and no per-row rule uses the run. Unpriceable on bench_npc (no run IDs).
5. **Isotope-resolved fragment composition.** timsTOF M+1/M+2 fix S/Cl/Br per fragment; bench candidates are same-formula by construction and the judge has 4 formula-different pairs, so the ceiling is ≤4 molecules.

## Kill test #1

`bench_npc`: 655 ftA-covered molecules, baseline z(sc)+z(gl)+z(pop), MRR@25 0.66238 (fit 0.65799 / test 0.66662), md5 halves. Every acyclic single-bond cut gives two pieces; ion m/z = piece + carrier + generic losses ±1 H; score = IDF-weighted explained intensity, z within molecule; lambda frozen on fit.

- **Strict model** (no loss allowance): 297 baseline rank-1 errors, 168 tie exactly; truth > impostor 57, < 72. Fit picks λ=0.05, fit dMRR **+0.0005**; test **+0.0039**, CI95 **[+0.0004, +0.0088]**, W/L 15/9.
- **Random-jitter control** (300 draws): test **+0.0034** at λ=0.05, 43 % of draws ≥ the observed +0.0039; fit-selected random test +0.0006, and its fit gain (+0.0029) is six times the signal's. The gain is Jensen on tie-broken 1/r, not structure.
- **Extended model** (H₂O/CO/CO₂/NH₃ allowances, median 10.4 % of intensity explained): 122/297 still tie, pair direction 78 > 97, and the fit half selects λ=0. No usable gain either way.

**NO-GO.** The cheap version of the fragmentation family carries no rank signal. The live version is a full fragmentation tree, which is not cheap. What survives is the control: every tie-averaged dMRR arm needs a random-jitter arm, because 1/r is convex and small perturbations gain for free.
