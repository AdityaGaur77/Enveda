# IDEAS2-DSF — six untried kinds; the falsifiable one is dead

Seed `swap / crowd decides / weather / animal / Hokkaido stairwell / ticket` = a molecule's 25-row stairwell, its
rival crowd, the rank-1 ticket, run-to-run weather. That gave idea 5; one animal under changing weather, idea 3.

## Defaults rejected

1. **Another rank-1 swap on a precomputed channel** (GLACIER, view majority, popularity). `an_gold` priced eight
   such arms at −0.004…+0.004; I tested only a *new* signal in that shape.
2. **Blend a public notebook or retune a fusion λ.** The 78-arm/217-score ledger peaks near +0.006 per knob while
   91 teams sit on 0.521.
3. **Widen pool/library/analog channels for the ~40 % absent truths.** `an_pool`, `an_cold`, `an_mix`, `an_gen`,
   `an_origin` are all NO-GO; hidden molecules have no close relatives.

**Ceiling.** 71 judge truths sit at rank 2; an oracle flipping all is +0.152 judge. One public flip is +0.004 and
this family transfers at ~2 %, so the oracle is ≈+0.003 (0.75 molecule). Three molecules needs >10 % transfer from
a *perfect* reranker; reranking cannot close +0.019.

## Six ideas, different in kind

| # | mechanism | why it transfers | cheapest falsification | h |
|---|---|---|---|---|
| 1 | Spectrum→structure de novo model (FRIGID/MS-BART), formula-matched, hedged at rank 2. No library anchor, so it reaches molecules in no database. | The 40–45 % absent bucket is the only mass reranking cannot touch; it reads only the query spectrum. | Top-1 on a leak-free NP holdout with truth removed from every pool; 2.6 GB weights + GPU, absent here. | 10–14 |
| 2 | Predict-then-match: decode one structure from FPNet's predicted fingerprint, then rank the 25 by similarity to it. Marginal substructure evidence becomes a joint hypothesis. | Same-formula isomers share marginal substructure probabilities; the joint structure is the evidence the scorer discards. | Needs per-candidate fingerprints (`work/fptwins`); judge top-25 by rank+similarity. | 6 |
| 3 | Cross-CE replication: score the list per spectrum, promote candidates that are top-k everywhere. | The hidden test has 4.4 spectra/molecule (`work/msgpt/sim*_test.parquet`); the judge ships one snapshot, so cannot price it. | Re-score top-25 per CE on the sim parquets; intersection precision on rank-1 pairs. | 5 |
| 4 | Isotope-envelope formula audit: read M+1/M+2 to constrain S/Cl/Br, re-test the formula, change the set. | Isotope ratios are instrument physics, identical offline and hidden, not a library property. | Oracle ceiling is the 4 T5 judge molecules, ≤+0.011 judge — dead by arithmetic. | 3 |
| 5 | Set-level hub deflation: penalise candidates that are structural hubs of their pool (mean Morgan Tanimoto to the others). Generic decoys cluster; a real NP is specific to its spectrum. | SMILES-only — no library, popularity or memorised model — so it computes on the hidden batch exactly as here. | Judge, 234 molecules, fit/test halves, tie-averaged MRR. **Run below.** | 1 |
| 6 | Biosynthetic substitution-pattern prior: count how often each arrangement occurs across NP structures (3,4- vs 2,5-dihydroxy), score isomers by frequency. | A property of NP structure space; must partial out PubChem counts to avoid the running popularity test. | Pairwise direction on the 71 rank-2 pairs from LOTUS/COCONUT counts. | 4 |

## The test I ran (idea 5)

`ideas2/dsf/test_centrality.py` reproduces baseline 0.62102. Rank-controlled point-biserial(centrality, truth) =
**+0.078**: 67.6 % of rank-2 truths are more central than the incumbent; 25.8 % of rank-1 truths lose to a more
central rank-2. A pure 1↔2 swap (margin 0) fires 53 times per half: fit **+0.047**, test **+0.055**, CI95
**[+0.012, +0.102]**. As a bonus term it is not robust: fit-frozen λ=2 gives test +0.011, CI [−0.023, +0.046];
mean-top-3 and formula-only give +0.0001 and −0.003. Deployable only as a swap, 2 % transfer makes it **+0.001
board**. **NO-GO.**

## What I would do with the week left

Only idea 1 can reach 3 molecules, and it is a GPU job: bundle MS-BART weights, generate one structure per molecule,
insert at rank 2 when the formula matches, measure on the board. The rest is dead (4,5), unpriceable here (3), or
needs a scorer we lack (2,6). +0.019 from reranking is unreachable; one de novo hedge is the honest target, floor
0.524–0.527.
