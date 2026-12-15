DONE
# IDEAS3 — glm

**Verdict: NO-GO.** Reading the fingerprint head's evidence instead of its verdict moves no truth's rank: confidence-weighted readout −0.0001 [−0.0002, +0.0000], W-L 0; as its own z-channel −0.0056 [−0.0142, +0.0032]. The free row arms died too.

## Defaults rejected
1. **Another rerank feature or gate on existing channels** — the an_gate/an_cols graveyard: 34 arms, none positive.
2. **Flip popularity (demote the popular isomer)** — p524pop lost −0.064; a "rare-isomer prior" is popularity wearing the other sign.
3. **A new scorer or merged spectra** — nnens134 −0.010; CE paths and consensus spectrum NO-GO; no GPU here.

## Five ideas, different in kind
1. **Fingerprint-evidence readout** (scoring-side). Deployed fp = P·F/2048 reads only bits the candidate HAS, uniformly over 2048; same-formula isomers differ in a few of ~47 set bits, which uniform averaging drowns; the neural channel is the bench's weak link (MRR 0.271 vs 0.530). PICKED.
2. **Same-formula hard-negative retraining** (training-side). The kit draws random negatives; bench_npc is an isomer exam. The paid synth corpus (2.4M GLACIER-sim spectra, 446k COCONUT structures) permits same-formula-only negatives. Needs GPU — not run.
3. **Precursor-consistent row hygiene** (measurement-side). 230/2063 rows have precursor m/z inconsistent with the annotated adduct (>20 ppm): wrong-molecule rows into the encoder. Ran free (R2).
4. **Row-dispersion aggregation** (aggregation). 552/655 molecules have 2–4 spectra rows; the score averages them. Ran free (R1); topic-adjacent to consensus spectrum (dead), mechanism-different: nothing merged.
5. **Adduct-annotation repair** (metadata). Fix misannotated adducts by exact-mass arithmetic before embedding. Killed by count: 0 of the 230 bad rows fit another kit adduct — chimeras, not misannotations.

## Kill test (bench_npc, 655 nn+ftA; baseline reproduced, max diff 0.0)
md5-parity fit/test 322/333; one scalar per family chosen on the fit half; tie-averaged MRR@25; 10k bootstrap; rank-1 W/L.

| arm | fit dMRR | test dMRR [CI95] | W-L |
|---|---|---|---|
| A0 cos only | −0.0003 | −0.0015 [−0.0046, +0.0002] | −1 |
| A1 confidence-weighted fp in sc | −0.0018 | −0.0001 [−0.0002, +0.0000] | 0 |
| A2 full-agreement fp in sc | +0.0000 | +0.0000 [+0.0000, +0.0000] | 0 |
| B0 incumbent fp z-channel, w*.25 | +0.0015 | −0.0041 [−0.0126, +0.0044] | 0 |
| B1 evidence fp z-channel, w*.25 | +0.0010 | −0.0056 [−0.0142, +0.0032] | −1 |
| R1 mean−λ·std rows, λ*1.0 | +0.0065 | **−0.0083 [−0.0175, −0.0006]** | 1W/5L |
| R2 drop ppm-inconsistent rows | −0.0012 | −0.0020 [−0.0087, +0.0038] | −1 |

## Why it died
The confidence gradient exists (median |2σ(P)−1| = 0.77) but squashing logits (A2) or weighting by it (A1) ranks candidates nearly identically to the raw logit sum (|P| p10 0.6, p90 3.4); MRR@25 only sees the truth's rank, which never moved. B0/B1: the fp signal is already spent inside sc. R1's negative is the finding: candidates whose score swings across rows are enriched for truth (spectra change with CE/ladder); stable-mediocre ones are decoys.

## What survives
Only idea 2: hard-negative isomer retraining on the synth corpus (GPU pack job).

Code: `analysis/deepseek/ideas3/glm/{scout,dump_fp,kill_fp,saturation}.py` + `dump_npc.pkl`.
