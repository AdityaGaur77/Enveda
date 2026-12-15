# Own research 2026-12-08 (main session)

## Loss budget at 0.531
- Absent truths (not in shipped 25): ~39% of molecules -> ~0.39 of MRR lost. Present but not rank 1: ~0.08.
- absent.md (12-0x): absent truths ARE in PubChem/COCONUT (big_identity 894/894, big_presence 2389/2623), at median
  rank 622 of a ~14k-row +-10 ppm window under sanpier v1; deployable deep gain then was +0.0048 (5 slots). NO-GO then.
- an_iso75: the 75 present-not-rank-1 are same-formula constitutional isomers; subformula peak explanation is
  identical for truth and impostor in 34/34 -> composition-level evidence cannot split them.
- Chemotaxonomy / LOTUS / organism / popularity priors: all closed (bench and board).

## The only open "big" lever
Deep same-formula rescoring with the 4 new jnliang scorers (V10, V9, CP, V11), which did not exist when big_depth ran.
R5_DEEP measures it leak-free (200 held-out queries, same-formula pools from PubChem tier + v2-pool + COCONUT,
median 642, truth in pool 87.5%). GO bar: top-25 far above big_depth's 10%.

## Deployment if GO
- p531 does NOT attach ahmedberatozer/casmi26-pubchem-tier (pc_mass.npy, pc_off.npy, pc_smiles.npy); add it to
  dataset_sources (check every rglob'd file is covered).
- Per molecule: leader formula (from shipped rank 1, already formula-consensus checked) -> same-formula rows in the
  +-10 ppm window -> score top D (300?) with the 4 scorers the e160 cell already loads -> 4/4 agreement + z margin ->
  insert at rank 2 (or rank 1 swap under the C2 rule). Budget: e160 already spends ~25 min on 4 scorers for ~25
  candidates x 400; need per-candidate speed from R5_DEEP (r5_prof_v10.py).
- Side pools already computed per molecule in V66AG (e004_candidate_inputs.json: prefusion 25, engine2 40, pubchem
  25, base_tail 60, fusion_overflow 15) = ~150 extra candidates the neural scorers never see. A cheap middle step:
  score that union with the 4 scorers, 4/4-agreed outsider -> rank 2.

## Public 12-08
- Frontier still 0.531. swx7ppj "E1 541" has no score (copied as p531e1). banany338 v26 (arms a+b) pending.
- FLARE / SpecBridge: no usable weights.

## Timings (R5_DEEP, local CPU, 8 threads, depth 300)
- per candidate, 4 scorers: V10 ~0.30 s, V9 ~0.09 s, CP ~0.03 s, V11 ~0.08 s (+ sanpier 0.002 s) => ~0.5 s/cand.
- 400 molecules x depth 100 = 40k cands => ~5.5 h single-thread CPU; Kaggle has 4 cores + T4 -> maybe 1-2 h. Depth
  300 does not fit next to the existing pipeline; depth ~100 might. V10 dominates (fragment enumeration).
- r5_diff.md: only a code map; its NO-GO = "no CONTROL", not evidence against p531.

## Lit: selective prediction (arXiv 2603.10950v2, read via summary)
- Rank-1 correctness is best predicted by candidate-ranking entropy / softmax confidence (relAURC 0.347 / 0.366);
  top1-top2 score gap is clearly worse (0.439); candidate-set size alone 0.548; reliability falls as the
  same-formula pool grows. No test of "second model overrules rank 1".
- Candidate arm (not built): order the C2 swap cap by LOW leader confidence (softmax over the fused neural z of the
  top-25, or its entropy) instead of the min-margin; optionally require same-formula pool <= N. Different in kind
  from seaglass's fused-margin ordering.

## R6_E1 interim (panel_bv, 227 mols): E1 as deployed fires 8, fixes 2 / breaks 0 (+0.005, CI 0..+0.012);
looser variants (win frac 0.5 or higher margins) go negative. Keep p531e1 as built.
## 12-08 LB: p524ce 0.523 -> stepped-CE drop dead; p531ce dropped.

## R5_DEEP GO (scorer) — 12-08
- 151 clean external queries (34 tautomer-variants of train keys removed), depth 300: fused top25 87.1% [74,97] when
  truth in prefix, top1 32%, median 3; crossphys alone 90.3% top25; sanpier 25.8%. Depth 100: top25 94.5, top1 43.6.
  Shuffle / jitter controls ~0. Board price (insert top-k at 2..k+1, keep leader): +0.067 at rescue rate 0.87; break-
  even rescue 0.32; at the class-3 rate 0.10 (big_depth, old scorer) -0.028.
- My r8_analyze on r5_scores_300 (all 200, no leak wall): cp+v11 top25 94%, median 2.5 (54 present); random 46%.
- Caveat: hidden misses are the HARD cases (selection bias). R8_TIMS tests timsTOF NPs held out from V-model training.
- Runtime: commit run 12 mols = 0.76 h session; the 400-mol rerun length unknown (guards at 7.25 h analog, 8.8 h C2).
  Idea: launch deep scoring as a background CPU subprocess early (needs the leader formula -> start after the
  snapshot cell 36, or score all formulas of the top-5 frozen candidates).

## 12-08 later (main session)
- Random 300/600 cap of the same-formula pool loses most truths: timsTOF pools median 8854 (R8_TIMS). r9_prefilter.py (r8_full): CP top100 keeps top25 .854 of .896.
- Cheap filters on timsTOF capped-2000 pools (r9_tims_prefilter.py, r9_san_tims.py): truth in top600: sanpier .90, popularity .46, random .33, NP-score .26. Hidden-like truths here are drug-like enveda-180, not NP-like.
- R9 (agent): exact 3-stage design: kept 87.5%, top1 49%, top3 65%, top25 82%; sanpier train leak 93/104 (val 11: same recall).
- LB 12-08: e1 0.464, pos 0.520, c30 0.531. p531dp v2 commit: all 12 commit molecules lib-guarded (nothing ran); v3 = dry run without guard.
- Time risk: p531s guards go to 8.8 h; v4 (local) moves deep start/abort to 8.3/8.75 h and orders by weakest lib match.
