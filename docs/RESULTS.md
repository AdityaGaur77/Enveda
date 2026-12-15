# All submissions

233 submissions from 2026-10-03 to 2026-12-14 (229 scored). Public = about 125 of the 400 hidden molecules; private = the other ~275, revealed after the deadline.
Raw data: [submissions.csv](submissions.csv). Chart: [public_vs_private.png](public_vs_private.png).

## Final selection

| Pick | Public | Private |
|---|---|---|
| p531wcap | 0.543 | 0.373 |
| p531rbu | 0.543 | 0.371 |

Final private score = the better pick = **0.373**. The best private score among all our submissions was **0.379** (three of them: v57/v58 GLACIER fine-tune ensembles on Oct 15-16, and p531wcn on Dec 12).

## Top 15 by private score

| Date (UTC) | Public | Private | What it was |
|---|---|---|---|
| 2026-12-12 19:42 | 0.543 | 0.379 | (submitted from the Kaggle website, no description) |
| 2026-10-16 00:06 | 0.452 | 0.379 | v58 (base 0.452 = O + ensemble stock/ft v2 GLACIER): stock GLACIER weight 0.5 [GPU] |
| 2026-10-15 06:17 | 0.441 | 0.379 | v57 (base 0.445 = O): + GLACIER ft v2 (Enveda timsTOF own slot + NP library spectra, step 18576) + all 10 adducts for molecules without [M+H]+ [GPU] |
| 2026-10-15 07:02 | 0.441 | 0.379 | v57 (base 0.445 = O): + GLACIER ft v2 (Enveda timsTOF own slot + NP library spectra, step 18576) [M+H]+ only [GPU] |
| 2026-10-16 00:27 | 0.453 | 0.376 | v59 (base 0.452 = O + ensemble stock/ft v2 GLACIER): + ft v2 GLACIER for molecules without [M+H]+ [GPU] |
| 2026-10-17 03:38 | 0.453 | 0.376 | v60 (base 0.453 = Q = ensemble stock/ft v2 + ft v2 where no [M+H]+): + ft v2 last.pt as 3rd member [GPU] |
| 2026-10-15 17:34 | 0.452 | 0.376 | v58 (base 0.445 = O): + GLACIER ensemble = mean of stock and ft v2 GLACIER scores ([M+H]+) [GPU] |
| 2026-10-16 00:01 | 0.452 | 0.376 | v58 (base 0.452 = O + ensemble stock/ft v2 GLACIER): ensemble as mean of per-molecule z [GPU] |
| 2026-10-18 12:34 | 0.445 | 0.376 | v64 (S 0.461 + MIST NPLIB1 fingerprint re-scorer, MS-GPT release): MIST re-scorer weight 0.5 [GPU] |
| 2026-10-17 03:11 | 0.449 | 0.375 | v60 (base 0.453 = Q = ensemble stock/ft v2 + ft v2 where no [M+H]+): + ft2b as 3rd member [GPU] |
| 2026-10-15 07:02 | 0.437 | 0.374 | v57 (base 0.445 = O): + GLACIER ft v2 (Enveda timsTOF own slot + NP library spectra, step 18576) + all 10 adducts everywhere [GPU] |
| 2026-10-10 00:01 | 0.400 | 0.374 | v50 (base 0.432 = no ICEBERG + V18 promotion): + metric fusion + safe tail + PubChem join N 50 (lib < 0.7) [GPU] |
| 2026-12-12 02:10 | 0.543 | 0.373 | p531wca [GPU]: p531r2w + arm-a cap 15->25 + arm-b caps 15->30 |
| 2026-12-12 02:59 | 0.543 | 0.373 | p531wcap [GPU]: p531r2w + arm-b caps 15->30 (non-weak + weak) |
| 2026-12-12 03:00 | 0.543 | 0.373 | p531tnc [GPU]: p531r2w + V11-TNP fine-tune + arm-a cap 25 + arm-b caps 30 |

## Top 15 by public score

| Date (UTC) | Public | Private | What it was |
|---|---|---|---|
| 2026-12-12 19:42 | 0.543 | 0.379 | (submitted from the Kaggle website, no description) |
| 2026-12-12 02:10 | 0.543 | 0.373 | p531wca [GPU]: p531r2w + arm-a cap 15->25 + arm-b caps 15->30 |
| 2026-12-12 02:59 | 0.543 | 0.373 | p531wcap [GPU]: p531r2w + arm-b caps 15->30 (non-weak + weak) |
| 2026-12-12 03:00 | 0.543 | 0.373 | p531tnc [GPU]: p531r2w + V11-TNP fine-tune + arm-a cap 25 + arm-b caps 30 |
| 2026-12-13 06:08 | 0.543 | 0.373 | p531wc50w [GPU]: wcap + arm-b weak cap 30->50 |
| 2026-12-13 07:23 | 0.543 | 0.373 | (submitted from the Kaggle website, no description) |
| 2026-12-14 09:10 | 0.543 | 0.373 | p531rb [GPU]: wcap + ring-closure swap (same formula, >=5 fewer rot bonds, CP #1) |
| 2026-12-14 09:58 | 0.543 | 0.373 | p531rb2 [GPU]: wcap + ring-closure swap, CP #1 or 2-of-4 #1 |
| 2026-12-14 10:10 | 0.543 | 0.373 | p531dpc [GPU]: wcap + arm-b deep rank-4+ 4/4 challenger, nonweak only |
| 2026-12-14 09:10 | 0.543 | 0.371 | p531rbu [GPU]: wcu + ring-closure swap |
| 2026-12-14 11:32 | 0.543 | 0.364 | p531hmx [GPU]: hail mary = wcu + no fused gate + no lib guard (arm b) + ring swap v2 |
| 2026-12-11 01:04 | 0.539 | 0.371 | p531r2w [GPU]: p531r2b + rank-2 swap also on weak ICE-covered lists (4/4 neural, cap 15) |
| 2026-12-12 02:10 | 0.539 | 0.371 | p531tnw [GPU]: p531r2w + V11-TNP fine-tuned V11 in e160 (dataset casmi26-v11tnp-ckpt) |
| 2026-12-11 01:04 | 0.535 | 0.366 | p531pst [GPU]: p531r2b + PS-T (confident test molecules lend spectra to VT parent-spectrum term) |
| 2026-12-13 04:53 | 0.531 | 0.373 | p531wcg [GPU]: wcap + arm-b V10-ratio guard 2.0 |

## Every submission, in time order

| Date (UTC) | Public | Private | What it was |
|---|---|---|---|
| 2026-10-03 01:50 | 0.419 | 0.357 | base: public v29 recipe (fork) |
| 2026-10-03 06:43 | 0.419 | 0.357 | base v29 fork, T4x2 GPU |
| 2026-10-03 08:12 | 0.396 | 0.356 | exp pop2: popularity weights doubled (pool 0.30, pubchem 0.50) |
| 2026-10-03 08:12 | 0.406 | 0.355 | exp np1: LOTUS/NPAtlas +2 pop units in pool re-rank |
| 2026-10-03 08:49 | 0.396 | 0.348 | e3: final-list popularity re-scorer lam 0.5 (same-formula groups) |
| 2026-10-04 02:13 | 0.389 | 0.324 | e6: train candidates with library max-sim < 0.4 moved behind the others [GPU] |
| 2026-10-04 02:14 | 0.391 | 0.339 | e4: clean pool channel as 3rd RRF vote, beta 0.5 [GPU] |
| 2026-10-04 02:14 | 0.015 | 0.003 | probe: final lists keep only generated (class-3) candidates [GPU] |
| 2026-10-04 02:14 | 0.188 | 0.150 | probe: clean pool channel (FPNet A+B + 0.25 pop), COCONUT-only [GPU] |
| 2026-10-04 02:14 | 0.235 | 0.179 | probe: final lists keep only COCONUT (non-train pool) candidates [GPU] |
| 2026-10-05 00:01 | 0.420 | 0.356 | (submitted from the Kaggle website, no description) |
| 2026-10-05 00:41 | 0.394 | 0.331 | e5: PubChem vendor bonus (np-spec 2, bioactive 2, log vendors 1; no TCM) in all popularity priors [GPU] |
| 2026-10-05 00:41 | 0.394 | 0.338 | GPU reference: v29 behaviour (v34 base, all knobs off), byod GPU image |
| 2026-10-05 00:42 | 0.388 | 0.322 | e8: flatter rank fusion, KRR 3 -> 10 [GPU] |
| 2026-10-05 00:42 | 0.400 | 0.338 | e7: engine-2 fusion weight 0.6 -> 1.0 [GPU] |
| 2026-10-06 00:28 | 0.382 | 0.341 | v45: no forward models (no ICEBERG, GLACIER weight 0) + engine-2 pair tail 0.15 + final clean [GPU] |
| 2026-10-06 00:28 | 0.424 | 0.366 | v45: no ICEBERG (GLACIER on final list only) + engine-2 pair tail 0.15 + final clean [GPU] |
| 2026-10-06 00:28 | 0.417 | 0.360 | v45: ICEBERG only on 70 lowest lib_max molecules + engine-2 pair tail 0.15 + final clean (v44-like, deterministic) [GPU] |
| 2026-10-06 00:29 | 0.398 | 0.341 | v45: ICEBERG on all molecules + GLOBAL-scale isomer fusion (no per-group z) + pair tail 0.15 + clean [GPU] |
| 2026-10-06 00:29 | 0.413 | 0.356 | v45: ICEBERG only on 150 lowest lib_max molecules + engine-2 pair tail 0.15 + final clean [GPU] |
| 2026-10-07 00:25 | 0.391 | 0.340 | v46 (no ICEBERG, pair tail 0.15, clean): GLACIER weight 1 -> 2 [GPU] |
| 2026-10-07 00:26 | 0.426 | 0.358 | v46 (no ICEBERG, pair tail 0.15, clean): GLACIER with global-scale fusion [GPU] |
| 2026-10-07 00:26 | 0.372 | 0.315 | v46 (no ICEBERG, pair tail 0.15, clean): GLACIER weight 1 -> 4 [GPU] |
| 2026-10-07 00:27 | 0.394 | 0.361 | v46 (no ICEBERG, pair tail 0.15, clean): e5 vendor bonus [GPU] |
| 2026-10-07 00:27 | 0.393 | 0.356 | v46 (no ICEBERG, pair tail 0.15, clean): GLACIER also re-orders engine-1 base lists [GPU] |
| 2026-10-08 00:27 | 0.432 | 0.365 | v47 (ice0 settings): PubChem top -> rank 1 if (S>6 and pop>=5) or rel>250 (public V18 rule) [GPU] |
| 2026-10-08 00:27 | 0.424 | 0.361 | v47 (ice0 settings): PubChem top -> rank 1 if S>6 and pop>=5 (public b417 rule) [GPU] |
| 2026-10-08 00:28 | 0.428 | 0.358 | v47 (no ICEBERG, pair tail, clean): global fusion (0.420) + V18 promotion rule [GPU] |
| 2026-10-08 00:28 | 0.420 | 0.366 | v47 (ice0 settings): PubChem top -> rank 1 if S>5 and pop>=3 (looser) [GPU] |
| 2026-10-08 00:29 | 0.426 | 0.356 | v47 (no ICEBERG, pair tail, clean): global fusion (0.420) + b417 promotion rule [GPU] |
| 2026-10-09 01:29 | 0.427 | 0.363 | v48: per-group z fusion + V18 promotion + all public Apex v180 levers (v180 replica) [GPU] |
| 2026-10-09 01:30 | 0.432 | 0.364 | v48 (base 0.432 = no ICEBERG + V18 promotion): + engine-2 seeds 4, analog depth 250 [GPU] |
| 2026-10-09 01:30 | 0.428 | 0.360 | v48 (base 0.432 = no ICEBERG + V18 promotion): + rank-1 shields (library hit, both engines agree) [GPU] |
| 2026-10-09 01:31 | 0.432 | 0.361 | v48 (base 0.432 = no ICEBERG + V18 promotion): + promotion rel trigger 250 -> 150 [GPU] |
| 2026-10-09 01:31 | 0.423 | 0.363 | v48 (base 0.432 = no ICEBERG + V18 promotion): + pool pop 0.25, adduct recon, engine-2 0.7 if lib<0.7, formula cap, backfill [GPU] |
| 2026-10-10 00:00 | 0.434 | 0.368 | v50 (base 0.432 = no ICEBERG + V18 promotion): + metric-identity fusion + metric-safe tail (public flexonafft 0.436 route) [GPU] |
| 2026-10-10 00:00 | 0.397 | 0.370 | v49 (base 0.432 = no ICEBERG + V18 promotion): + PubChem join N 50, lib_max < 0.7 [GPU] |
| 2026-10-10 00:01 | 0.401 | 0.367 | v50 (base 0.432 = no ICEBERG + V18 promotion): + metric + join + engine-2 4 seeds + rel 150 [GPU] |
| 2026-10-10 00:01 | 0.400 | 0.374 | v50 (base 0.432 = no ICEBERG + V18 promotion): + metric fusion + safe tail + PubChem join N 50 (lib < 0.7) [GPU] |
| 2026-10-10 00:02 | 0.384 | 0.365 | v50 (base 0.432 = no ICEBERG + V18 promotion): + metric + join with library gate 0.9 [GPU] |
| 2026-10-11 00:34 | 0.434 | 0.363 | v51 (base 0.434 = B + metric fusion + safe tail): + fused list for GLACIER 40 -> 80 (public casmi-v13) [GPU] |
| 2026-10-11 00:54 | 0.439 | 0.363 | v51 (base 0.434 = B + metric fusion + safe tail): + fuse 80 + ICEBERG where GLACIER is blind (public casmi-v14 0.438) [GPU] |
| 2026-10-11 00:54 | 0.443 | 0.368 | v51 (base 0.434 = B + metric fusion + safe tail): + ICEBERG only where GLACIER is blind (no [M+H]+) (public casmi-v14) [GPU] |
| 2026-10-11 01:13 | 0.439 | 0.363 | v51 (base 0.434 = B + metric fusion + safe tail): + casmi-v14 levers + library-hit rank-1 shield [GPU] |
| 2026-10-11 01:16 | 0.439 | 0.363 | v51 (base 0.434 = B + metric fusion + safe tail): + casmi-v14 levers + engine-2 4 seeds [GPU] |
| 2026-10-12 00:07 | 0.444 | 0.367 | v52 (base 0.443 = metric + ICEBERG where GLACIER blind): + MetFrag-lite 0.5 where no simulator scores [GPU] |
| 2026-10-12 00:08 | 0.440 | 0.370 | v52 (base 0.443 = metric + ICEBERG where GLACIER blind): + ICEBERG weight 2 where GLACIER is blind [GPU] |
| 2026-10-12 00:08 | 0.437 | 0.365 | v52 (base 0.443 = metric + ICEBERG where GLACIER blind): + GLACIER on [M+Na]+ for molecules without [M+H]+ [GPU] |
| 2026-10-12 00:08 | 0.445 | 0.366 | v52 (base 0.443 = metric + ICEBERG where GLACIER blind): + MetFrag-lite 1.0 where no simulator scores [GPU] |
| 2026-10-12 00:25 | 0.444 | 0.370 | v52 (base 0.443 = metric + ICEBERG where GLACIER blind): + PubChem channel FPNet bank A+B+full1 [GPU] |
| 2026-10-13 01:14 | 0.445 | 0.368 | v54 (base 0.445 = metric + ICEBERG where blind + MetFrag gap): + GLACIER/ICEBERG score every listed candidate [GPU] |
| 2026-10-13 01:15 | 0.445 | 0.368 | v54 (base 0.445 = metric + ICEBERG where blind + MetFrag gap): + all candidates + cross-formula GLACIER 0.5 [GPU] |
| 2026-10-13 01:32 | 0.433 | 0.345 | v54 (base 0.445 = metric + ICEBERG where blind + MetFrag gap): + engine-2 RRF weight 0.6 -> 0.45 [GPU] |
| 2026-10-13 01:34 | 0.434 | 0.364 | v54 (base 0.445 = metric + ICEBERG where blind + MetFrag gap): + MetFrag-lite 0.3 next to GLACIER in every group [GPU] |
| 2026-10-13 01:49 | 0.442 | 0.361 | v54 (base 0.445 = metric + ICEBERG where blind + MetFrag gap): + engine-2 pair tail off [GPU] |
| 2026-10-14 00:00 | 0.441 | 0.365 | v56 (base 0.445 = O): + GLACIER one prediction per CE for merged-CE spectra (panel GL MRR 0.601 -> 0.618) [GPU] |
| 2026-10-14 00:35 | 0.421 | 0.366 | v56 (base 0.445 = O): + engine-1 FPNet bank full1+A (never tested) [GPU] |
| 2026-10-14 00:54 | 0.445 | 0.368 | v56 (base 0.445 = O): + stack of 0.445 ties: GL_ALLCAND + PC_BANK AB+full1 + PROMO_S_TAU 7 [GPU] |
| 2026-10-14 01:14 | 0.440 | 0.368 | v56 (base 0.445 = O): + stack of 0.445 ties + GLACIER CE each [GPU] |
| 2026-10-14 01:32 | 0.437 | 0.366 | v56 (base 0.445 = O): + ICEBERG weight 0.5 where GLACIER is blind (ICE_LAM 2 was 0.440) [GPU] |
| 2026-10-15 04:19 | 0.439 | 0.366 | v56 (base 0.445 = O): + GLACIER fine-tuned on Enveda timsTOF (ft v1 step 5444) + all 10 adducts everywhere [GPU] |
| 2026-10-15 06:17 | 0.441 | 0.379 | v57 (base 0.445 = O): + GLACIER ft v2 (Enveda timsTOF own slot + NP library spectra, step 18576) + all 10 adducts for molecules without [M+H]+ [GPU] |
| 2026-10-15 07:02 | 0.437 | 0.374 | v57 (base 0.445 = O): + GLACIER ft v2 (Enveda timsTOF own slot + NP library spectra, step 18576) + all 10 adducts everywhere [GPU] |
| 2026-10-15 07:02 | 0.441 | 0.379 | v57 (base 0.445 = O): + GLACIER ft v2 (Enveda timsTOF own slot + NP library spectra, step 18576) [M+H]+ only [GPU] |
| 2026-10-15 17:34 | 0.452 | 0.376 | v58 (base 0.445 = O): + GLACIER ensemble = mean of stock and ft v2 GLACIER scores ([M+H]+) [GPU] |
| 2026-10-16 00:01 | 0.452 | 0.376 | v58 (base 0.452 = O + ensemble stock/ft v2 GLACIER): ensemble as mean of per-molecule z [GPU] |
| 2026-10-16 00:04 | 0.452 | 0.373 | v58 (base 0.452 = O + ensemble stock/ft v2 GLACIER): stock GLACIER weight 2 [GPU] |
| 2026-10-16 00:06 | 0.452 | 0.379 | v58 (base 0.452 = O + ensemble stock/ft v2 GLACIER): stock GLACIER weight 0.5 [GPU] |
| 2026-10-16 00:27 | 0.447 | 0.364 | v58 (base 0.452 = O + ensemble stock/ft v2 GLACIER): partner = ft v1 instead of ft v2 [GPU] |
| 2026-10-16 00:27 | 0.453 | 0.376 | v59 (base 0.452 = O + ensemble stock/ft v2 GLACIER): + ft v2 GLACIER for molecules without [M+H]+ [GPU] |
| 2026-10-17 03:11 | 0.449 | 0.375 | v60 (base 0.453 = Q = ensemble stock/ft v2 + ft v2 where no [M+H]+): + ft2b as 3rd member [GPU] |
| 2026-10-17 03:21 | 0.445 | 0.373 | v60 (base 0.453 = Q = ensemble stock/ft v2 + ft v2 where no [M+H]+): + ft2b + ft2 last + ft2b last (5 members) [GPU] |
| 2026-10-17 03:38 | 0.453 | 0.376 | v60 (base 0.453 = Q = ensemble stock/ft v2 + ft v2 where no [M+H]+): + ft v2 last.pt as 3rd member [GPU] |
| 2026-10-17 03:43 | 0.448 | 0.373 | v60 (base 0.453 = Q = ensemble stock/ft v2 + ft v2 where no [M+H]+): + ft2b + ft4 (4 members) [GPU] |
| 2026-10-17 03:58 | 0.456 | 0.372 | v60 (base 0.453 = Q = ensemble stock/ft v2 + ft v2 where no [M+H]+): GL_LAM 1.25 [GPU] |
| 2026-10-18 11:48 | 0.411 | 0.344 | v64 (S 0.461 + MIST NPLIB1 fingerprint re-scorer, MS-GPT release): MIST re-scorer weight 2 (panel best) [GPU] |
| 2026-10-18 12:34 | 0.445 | 0.376 | v64 (S 0.461 + MIST NPLIB1 fingerprint re-scorer, MS-GPT release): MIST re-scorer weight 0.5 [GPU] |
| 2026-10-18 12:35 | 0.405 | 0.350 | v64 (S 0.461 + MIST NPLIB1 fingerprint re-scorer, MS-GPT release): MIST weight 2 + GLACIER weight 1.0 [GPU] |
| 2026-10-18 19:06 | - | - | (submitted from the Kaggle website, no description) |
| 2026-10-18 19:06 | - | - | (submitted from the Kaggle website, no description) |
| 2026-10-19 01:00 | 0.441 | 0.370 | v67 (S 0.461): new engine-1 ranker (trained on v66 sims) re-orders the top 60 [GPU] |
| 2026-10-19 01:03 | 0.446 | 0.366 | v67 (S 0.461): engine-1 top 60 by z(old ranker) + z(new ranker) [GPU] |
| 2026-10-19 01:22 | 0.452 | 0.363 | v67 (S 0.461): engine-1 top 60 by z(old ranker) + 0.5 z(new ranker) [GPU] |
| 2026-10-19 03:50 | 0.455 | 0.361 | v64 (S 0.461): engine-2 fusion weight 0.55 (0.65 lost 0.004) [GPU] |
| 2026-10-19 03:52 | 0.455 | 0.363 | v64 (S 0.461): engine-2 4 seeds + 250 analogs (+0.005 once on M) [GPU] |
| 2026-10-20 05:16 | 0.405 | 0.337 | v64 (S 0.461): PROBE engine 2 first (engine-2 fusion weight 100; engine 1 only fills behind) [GPU] |
| 2026-10-20 05:32 | 0.397 | 0.367 | v64 (S 0.461): PROBE engine 1 only (engine-2 fusion weight 0; engine 2 only fills behind) [GPU] |
| 2026-10-20 10:40 | 0.445 | 0.359 | v70 (S 0.461): + 3rd fused list = engine 2 re-run with megayak FPNets, weight 0.6 [GPU] |
| 2026-10-20 10:53 | 0.444 | 0.359 | v70 (S 0.461): + 3rd fused list = engine 2 re-run with megayak FPNets, weight 0.3 [GPU] |
| 2026-10-20 11:16 | 0.446 | 0.354 | v70 (S 0.461): + 3rd fused list = engine 2 re-run with megayak FPNets, weight 1.0 [GPU] |
| 2026-10-21 00:04 | 0.445 | 0.357 | v71 (S 0.461): 3rd list VOTES ONLY (engine 2 with megayak FPNets), weight 0.6 [GPU] |
| 2026-10-21 00:04 | 0.444 | 0.362 | v71 (S 0.461): 3rd list VOTES ONLY (engine 2 with megayak FPNets), weight 0.3 [GPU] |
| 2026-10-25 04:25 | 0.458 | 0.351 | (submitted from the Kaggle website, no description) |
| 2026-10-26 01:15 | 0.470 | 0.358 | p464 BEST (public 0.464 notebook + our GLACIER ensemble stock+ft2 best+last, GL_LAM 1.25) from ditygr [GPU] |
| 2026-10-26 15:33 | 0.460 | 0.354 | p464-gl125 (0.470) PROBE: popularity weights x1.5 (x0.5 gave 0.458) [GPU] |
| 2026-10-27 16:14 | 0.473 | 0.355 | p464-gl125 (0.470) + sanpier neural RRF re-order 0.25/0.5 (public Spectral Parallax V2 step) [GPU] |
| 2026-10-28 01:01 | 0.463 | 0.350 | p464-gl125-nn (0.473) + class-3 generator parents 6->20 [GPU] |
| 2026-10-28 05:31 | 0.470 | 0.353 | p464-gl125-nn (0.473) + Parallax MetFrag-lite overlay + evidence-anchored tail recovery (public 0.472 steps) [GPU] |
| 2026-10-28 07:17 | 0.470 | 0.346 | p464-gl125 (0.470) + sanpier neural RRF 0.25/1.0 (Parallax V4 bold mid weight) [GPU] |
| 2026-10-28 17:13 | 0.471 | 0.350 | p464-gl125 + neural V2 + busyaprime variant M (Parallax overlay leader moves on ranks 2+ at 0.75) [GPU] |
| 2026-11-01 05:59 | 0.479 | 0.352 | public 0.479 midx exact dedup fill, verbatim on ditygr [GPU] |
| 2026-11-01 08:39 | 0.471 | 0.357 | public 0.479 midx + ditygr GLACIER ensemble (stock + ft2 best + last) GL_LAM 1.0 [GPU] |
| 2026-11-03 17:10 | 0.470 | 0.354 | public 0.480 neural ensemble + ditygr retrained nn2 seeds 1 3 4 (mean z) [GPU] |
| 2026-11-03 17:10 | 0.467 | 0.356 | public 0.479 midx with stock GLACIER REPLACED by ditygr clean ft2 A (ftA) [GPU] |
| 2026-11-04 01:32 | 0.480 | 0.356 | nn480 wmid90: 0.480 with ranks 2-25 neural weight 0.90 (src 0.75) [GPU] |
| 2026-11-04 01:32 | 0.480 | 0.356 | nn480 verbatim: public 0.480 neural ensemble (bgunshui) on ditygr [GPU] |
| 2026-11-04 01:57 | 0.475 | 0.345 | nn480 wtop35: 0.480 with rank-1 neural weight 0.35 (src 0.25) [GPU] |
| 2026-11-04 01:58 | 0.478 | 0.358 | nn480 pop15: 0.480 with doc-prior POP_W 0.15 (src 0.10) [GPU] |
| 2026-11-04 02:17 | 0.480 | 0.356 | nn480 resc3: 0.480 with tail rescue 3 outside candidates (src 0) [GPU] |
| 2026-11-05 06:47 | 0.478 | 0.361 | nn480 ice v2: 0.480 + hjyact timsTOF ICEBERG overlay (w 0.5, top 20, free; no cp313 rdkit wheel) [GPU] |
| 2026-11-05 07:48 | 0.467 | 0.356 | nn480 glA: 0.480 with stock GLACIER REPLACED by clean ftA (NP bench +3..4 top1) [GPU] |
| 2026-11-06 17:25 | 0.474 | 0.356 | nn480 ctrl: 0.480 nb + ditygr control scorer (bench_np top1 0.206 vs 0.143) on ours side; NOTE bgunshui ours model MISSING (source gone) [GPU] |
| 2026-11-07 03:56 | 0.461 | 0.356 | p482: public 0.482 (romanrozen v8; zz3t3rn41 copy with bgunshui model dataset) verbatim on ditygr [GPU] |
| 2026-11-07 03:57 | 0.452 | 0.353 | p482 glA: p482 + stock GLACIER REPLACED by clean ftA (fair test, bgunshui model present) [GPU] |
| 2026-11-07 21:28 | 0.480 | 0.356 | nn480 v2: 0.480 nb verbatim with bgunshui/casmi26-scorer-v2-model DATASET as ours (diagnose p482 0.461) [GPU] |
| 2026-11-08 09:40 | 0.481 | 0.353 | nn480 v2np: nn480-v2 + NP_W 0.12 only [GPU] |
| 2026-11-08 09:43 | 0.481 | 0.352 | nn480 v2k: nn480-v2 + 0.482 knobs SPEC_W 0.10 NP_W 0.12 LIB_HIT_GATE 0.78 [GPU] |
| 2026-11-08 20:50 | 0.478 | 0.352 | nn480 v2np30: nn480-v2 + NP_W 0.30 [GPU] |
| 2026-11-08 20:53 | 0.478 | 0.352 | nn480 v2np20: nn480-v2 + NP_W 0.20 [GPU] |
| 2026-11-09 00:00 | 0.440 | 0.299 | PROBE top-1 only of nn480-v2np (rank-profile probe, not a score attempt) [GPU] |
| 2026-11-09 00:04 | 0.477 | 0.343 | PROBE top-5 only of nn480-v2np (rank-profile probe, not a score attempt) [GPU] |
| 2026-11-09 02:05 | 0.461 | 0.356 | p482 img: p482 verbatim with the ORIGINAL docker image 9a6bcfda (p482 on 37c6 = 0.461) [GPU] |
| 2026-11-09 07:06 | 0.000 | 0.004 | PROBE ranks 26-50 of nn480-v2np (deep rank-profile probe, not a score attempt) [GPU] |
| 2026-11-09 16:33 | - | - | nn480 rrk: nn480-v2np + whole-order LGBM isomer reranker on top 20 (GLACIER feature; library hits protected) [GPU] |
| 2026-11-11 01:34 | 0.487 | 0.358 | p487: public 0.487 (alexchilton scorer-v80 + extlib TAU 0.80) verbatim on ditygr [GPU] |
| 2026-11-12 01:51 | 0.478 | 0.369 | p540-graft-overlay-v3 |
| 2026-11-12 02:29 | 0.482 | 0.364 | p540-graft-v4-guard |
| 2026-11-12 07:41 | - | - | oz500plus-adduct-3tier-rr8 |
| 2026-11-12 07:52 | 0.465 | 0.356 | oz500v2-source-c-freeze-r1 |
| 2026-11-12 08:19 | 0.486 | 0.355 | oz500v4-bundle-config-fix-500recipe |
| 2026-11-13 05:09 | 0.477 | 0.356 | oz500v5-source-D-gnps2-multims2 |
| 2026-11-16 01:09 | 0.492 | 0.359 | p492: public 0.492 (rogersjohnson l4-lam035 = p487 + N-1c network LAM 0.35) verbatim on ditygr [GPU] |
| 2026-11-17 07:37 | 0.122 | 0.120 | p494: public 0.494 (jtheyogi apex-0494-calibrated = p492 + LAM 0.38 + mass rank-1 + NP promo) verbatim on ditygr [GPU] |
| 2026-11-18 08:04 | 0.490 | 0.361 | p492-frigid v3: p492 + FRIGID de novo (fine-tuned MIST fp; offline top-1 timsTOF 48%, Enveda NP 27%) inserted at rank 2 when fp-sim >= 0.7; rank 1 untouched [GPU T4x2] |
| 2026-11-21 23:07 | 0.000 | 0.012 | PROBE frigid-new: only FRIGID top-1 when gated and NOT in the pipeline top 25, else C (counts new FRIGID truths) [GPU T4x2] |
| 2026-11-22 00:20 | 0.481 | 0.365 | p492-mist: p492 + fine-tuned MIST fingerprint re-rank (z(-log rank) + 0.75 z(loglik), lib >= 0.9 kept; offline timsTOF +0.044) [GPU] |
| 2026-11-22 07:57 | 0.498 | 0.368 | p498: verbatim public goodpjw2008 stack-aprior-uniq 0.498 (id_no dropped, image 37c6) [GPU] |
| 2026-11-22 08:13 | 0.500 | 0.367 | p500: verbatim public omerfarukmerey 0.500 (FR 3-25 after P5 tail; id_no dropped, author image fc72) [GPU] |
| 2026-11-23 06:42 | 0.500 | 0.369 | p500-w4: p500 with FR 3-25 weight 4.0 (was 3.0) [GPU] |
| 2026-11-23 06:42 | 0.500 | 0.367 | p500-nist: p500 + NIST rows removed from extlib (rule 750330 compliance) [GPU] |
| 2026-11-23 06:51 | 0.496 | 0.362 | p500-keep1: p500 with FR 3-25 locking only rank 1 (was 1-2) [GPU] |
| 2026-11-23 06:52 | 0.505 | 0.361 | p505: verbatim public goodpjw2008 Stack+NPX+E180X 1.1 0.505 (id_no dropped) [GPU] |
| 2026-11-23 08:53 | 0.505 | 0.361 | p505-nist: p505 + NIST rows removed from extlib (rule 750330 compliance) [GPU] |
| 2026-11-24 05:56 | 0.503 | 0.366 | p510-np6: p510 with NPX and NPF weights 0.6 (was 0.35) [GPU] |
| 2026-11-24 05:56 | 0.503 | 0.367 | p510: public ozertuu 0.510+ (NPF family prior, APRIOR 0.65, NISTClean; unused quantum dataset dropped) [GPU] |
| 2026-11-24 06:05 | 0.504 | 0.366 | p510-np10: p510 with NPX and NPF weights 1.0 (was 0.35) [GPU] |
| 2026-11-24 06:06 | 0.502 | 0.367 | p510-ap8: p510 with APRIOR weight 0.8 (was 0.65) [GPU] |
| 2026-11-24 06:16 | 0.503 | 0.368 | p510-libn: p510 + library-count prior on ranks 2-25 (lam 0.35, rank 1 locked) [GPU] |
| 2026-11-25 05:21 | 0.509 | 0.362 | vt509-nist: vt509 + NIST extlib rows removed (rule-safe) [GPU] |
| 2026-11-25 05:21 | 0.509 | 0.362 | vt509: public ishankarnick 0.509 verbatim (VT 47.7M virtual NP tier) [GPU] |
| 2026-11-25 05:32 | 0.499 | 0.362 | vt509-nist-np3: VT consensus W_NP 0.3 (n_parents prior on virtual candidates) [GPU] |
| 2026-11-25 05:35 | 0.509 | 0.362 | vt509-nist-post: NPX + E180X re-run after the VT tier [GPU] |
| 2026-11-25 05:53 | 0.509 | 0.364 | kz509: public kozykappa VT + NPF + c1 1.25 verbatim [GPU] |
| 2026-11-26 00:03 | 0.509 | 0.362 | vt509-nist-nbe50: VT NB neighbour anchors w 0.5 [GPU] |
| 2026-11-26 00:03 | 0.508 | 0.362 | vt509-nist-nbe25: VT NB neighbour anchors w 0.25 [GPU] |
| 2026-11-26 00:03 | 0.346 | 0.298 | vt509-nist-npl3: VT NPL prior W_NPL 0.3 [GPU] |
| 2026-11-26 00:04 | 0.507 | 0.362 | vt509-nist-lpg1: VT prior vt_lp_g1 [GPU] |
| 2026-11-26 00:04 | 0.508 | 0.362 | vt509-nist-kmax15: VT_RULE kmax 15 [GPU] |
| 2026-11-27 00:54 | 0.509 | 0.364 | vt509-nist-graftu: graft + simulated parents (union) [GPU] |
| 2026-11-27 00:54 | 0.505 | 0.366 | vt509-nist-graft: graft class-3 generator + consensus rule (measured parents) [GPU] |
| 2026-11-27 01:06 | 0.506 | 0.362 | vt509-nist-npl05c: NPL on both sides, W_NPL 0.05 [GPU v1] |
| 2026-11-27 01:17 | 0.509 | 0.360 | vt509-nist-graftu3: graft union, bolder rule (rank 1 at n_parents>=3) [GPU] |
| 2026-11-27 09:37 | 0.509 | 0.364 | vt509-nist-graftus: graft union + test-set siblings as parents [GPU] |
| 2026-11-28 00:23 | 0.509 | 0.362 | vt509-nist-uniqpost UNIQ dedup rerun after VT inserts GPU |
| 2026-11-28 01:18 | 0.509 | 0.364 | vt509-nist-graftun graft union NOSELF: query own duplicate removed, scored 5 to 204 molecules GPU |
| 2026-11-28 01:52 | 0.509 | 0.362 | p28formula hybrid exact-formula slot hygiene + same-formula enveda-180 backfill |
| 2026-11-28 01:53 | 0.509 | 0.361 | p28negmode negative-mode MetFrag-lite rerank on the negative-only molecules |
| 2026-11-28 02:51 | 0.509 | 0.349 | p28lookup rank1 = duplicate-row annotation: is the train label the compound or a relabelled decoy PROBE |
| 2026-11-29 00:00 | 0.455 | 0.339 | vt509-nist-rr8full: RR8 booster over the full 25 window, alpha 1 [GPU] |
| 2026-11-29 00:29 | 0.510 | 0.362 | vt509-nist-kmax1: VT kmax 1 [GPU] |
| 2026-11-29 00:29 | 0.511 | 0.358 | a511-nist: public 0.511 (alexchilton = junlaii v35 kmax1) + NIST extlib rows removed [GPU] |
| 2026-11-29 21:41 | 0.511 | 0.367 | a511-nist-fill68: VT fill block starts at rank 6 (protects pipeline ranks 3-5) [GPU] |
| 2026-11-29 21:42 | 0.510 | 0.367 | a511-nist-nofill: no VT fill block, VT touches rank 1 only [GPU] |
| 2026-11-30 00:01 | 0.511 | 0.358 | a511-nist-s3: 3rd VT scorer (v80 bundle, 0.15) [GPU] |
| 2026-11-30 00:01 | 0.503 | 0.347 | a511-nist-csp: unanimous per-spectrum frag veto, swap ranks 1-2 (cespread) [GPU] |
| 2026-11-30 00:01 | 0.503 | 0.347 | a511-nist-csp: unanimous per-spectrum frag veto, swap ranks 1-2 (cespread) [GPU] |
| 2026-11-30 01:55 | 0.511 | 0.358 | a511-nist-alt064: _NPX_ALT_MIN 0.64 [GPU] |
| 2026-11-30 02:30 | 0.490 | 0.353 | a511-nist-ext2: extlib2 Source C on (NIST rows blanked) + EXTLIB_TAU 0.78 [GPU] |
| 2026-12-01 00:16 | 0.511 | 0.353 | a511-nist-keep1off: APRIOR_KEEP1 False [GPU] |
| 2026-12-01 00:16 | 0.511 | 0.358 | a511-nist-dedup: final scorer-key dedup [GPU] |
| 2026-12-01 00:58 | 0.511 | 0.359 | a511-nist-notier2: no rank-2 library hedge (TIER2 None) [GPU] |
| 2026-12-01 00:58 | 0.504 | 0.359 | a511-nist-t88fn: EXTLIB_TAU 0.88 + 1% floor + stereo key, no rank-2 hedge [GPU] |
| 2026-12-01 01:38 | 0.507 | 0.358 | a511-nist-t88f: EXTLIB_TAU 0.88 + 1% floor + stereo key, hedge band 0.72-0.88 at rank 2 [GPU] |
| 2026-12-02 00:33 | 0.452 | 0.346 | p514-vt2-cpu: public 0.514 (kz exp355 ICE+GL H1N1) + vt2 two-step virtual derivatives [CPU] |
| 2026-12-02 03:59 | 0.514 | 0.365 | p514-kz [GPU]: public 0.514 copy (kozykappa exp355 ICE+GL H1N1), unchanged |
| 2026-12-02 04:04 | 0.504 | 0.366 | p514-vt2 [GPU]: p514-kz + vt2 two-step virtual derivatives, nfp rerank fix |
| 2026-12-02 06:18 | 0.509 | 0.372 | p514-lam0585 [GPU]: p514-kz + ICE/GL fusion lambdas [0.5,0.85] (leak-free bench GO) |
| 2026-12-02 06:39 | 0.509 | 0.371 | p514-lam0510 [GPU]: p514-kz + ICE/GL fusion lambdas [0.5,1.0] (leak-free bench GO) |
| 2026-12-04 18:41 | 0.521 | 0.363 | p521 [GPU]: copy of public kozykappa 0.521 isomer-fusion-as355, unchanged |
| 2026-12-06 02:31 | 0.524 | 0.364 | p524sp [GPU]: copy of public romantamrazov Spectral Parallax (0.524 + ICE/GL challenger promote), unchanged |
| 2026-12-06 02:31 | 0.524 | 0.364 | p524 [GPU]: copy of public omerfarukmerey 0.524 rerank-only-where-it-helps, unchanged |
| 2026-12-06 03:26 | 0.522 | 0.365 | p524s1 [GPU]: Spectral Parallax + AN2_TOP_SHARE 1.0 (kozykappa variant C); disjoint rows per an_stack524 |
| 2026-12-06 10:29 | 0.460 | 0.339 | p524pop [GPU]: p524 + promote more-popular same-formula isomer at ranks 2-5 over rank 1 (k=1; board probe of an_popiso/an_cols) |
| 2026-12-07 00:42 | 0.524 | 0.363 | p524st [GPU]: p524 + STRAT weak lib_tau 0.825->0.90 (bigger weak group) |
| 2026-12-07 00:47 | 0.517 | 0.360 | p524sn [GPU]: p524 + STRAT weak group incl. negative mode (pos-only condition dropped) |
| 2026-12-07 05:21 | 0.524 | 0.364 | p524ice [GPU]: p524 + ICEBERG budget 1500->2700 s (ICE needs ~1424 s for 400 mols; guard keeps session safe) |
| 2026-12-07 18:39 | 0.523 | 0.364 | (submitted from the Kaggle website, no description) |
| 2026-12-07 18:40 | 0.523 | 0.364 | p524si [GPU]: p524 + STRAT snapshot pre_icegl2 (weak group undoes ICE+GL only) |
| 2026-12-08 01:26 | 0.531 | 0.364 | p531s [GPU]: copy of public sanpier LB 0.531 Neural Rank-1 Swap, unchanged |
| 2026-12-08 02:19 | 0.531 | 0.364 | p531c30 [GPU]: p531 (sanpier 0.531 copy) + neural rank-1 swap cap 15->30 lists (arm a, ICE-blind) |
| 2026-12-08 02:20 | 0.531 | 0.364 | p531c30 [GPU]: p531 (sanpier 0.531 copy) + neural rank-1 swap cap 15->30 lists (arm a, ICE-blind) |
| 2026-12-08 03:43 | 0.527 | 0.362 | p531pos [GPU]: p531s, neural swap arm a skips negative-only lists (subq bench: neg overrule net -12) |
| 2026-12-08 03:44 | 0.464 | 0.328 | p531e1 [GPU]: p531s + swx7ppj E1 multispectrum rank1/2 group vote before neural swap |
| 2026-12-09 00:05 | 0.518 | 0.353 | p531dp [GPU]: p531s + deep same-formula PubChem rescoring (sanpier 500 -> CP 100 -> CP+V11), outsiders at ranks 2/4/6, rank 1 kept |
| 2026-12-09 17:50 | 0.531 | 0.365 | p531dpt [GPU]: probe, p531dp4 deep outsiders only at ranks 23/24/25 |
| 2026-12-09 17:51 | 0.518 | 0.347 | p531dvt [GPU]: probe, deep CP+V11 rescoring on the VT virtual NP tier (not PubChem), outsiders at ranks 2/4/6 |
| 2026-12-09 20:44 | 0.526 | 0.366 | p531xn [GPU]: ablation, p531s with ENABLE_NPX False |
| 2026-12-09 20:44 | 0.526 | 0.363 | p531xe [GPU]: ablation, p531s with ENABLE_E180X False |
| 2026-12-10 02:01 | 0.531 | 0.364 | p531fl [GPU]: p531s + FC overlay may not move rank 1 on library-matched lists (lib>=0.825; dead guard wired in) |
| 2026-12-10 02:29 | 0.524 | 0.352 | p531co3 [GPU]: p531s + COCONUT same-formula pool (0.25 CP + V10), weak group only, ranks 2-25, rank 1 untouched |
| 2026-12-10 02:53 | 0.529 | 0.364 | p531st [GPU]: ablation, p531s with STRAT_ON False (weak lists keep the e160 fusion order) |
| 2026-12-10 03:20 | 0.526 | 0.364 | p531ak [GPU]: p531s with APRIOR_KEEP1 False (adduct prior may move rank 1; ExtLib/lib>=0.90 still pinned) |
| 2026-12-10 03:42 | 0.521 | 0.366 | p531n1 [GPU]: ablation, p531s with ENABLE_N1C False |
| 2026-12-11 00:59 | 0.531 | 0.362 | p531sib [GPU]: p531r2b + SIB (rank 2 near-twin of an enveda-np-example takes rank 1) |
| 2026-12-11 01:04 | 0.535 | 0.366 | p531pst [GPU]: p531r2b + PS-T (confident test molecules lend spectra to VT parent-spectrum term) |
| 2026-12-11 01:04 | 0.539 | 0.371 | p531r2w [GPU]: p531r2b + rank-2 swap also on weak ICE-covered lists (4/4 neural, cap 15) |
| 2026-12-11 01:04 | 0.527 | 0.364 | p531net [GPU]: p531r2b + NETSWAP (rank 1<->2 when a network-linked test molecule rank 1 fits rank 2) |
| 2026-12-11 01:51 | 0.523 | 0.360 | p531sn [GPU]: p531r2b + SIB then NETSWAP (stack of the two new ideas) |
| 2026-12-12 02:10 | 0.543 | 0.373 | p531wca [GPU]: p531r2w + arm-a cap 15->25 + arm-b caps 15->30 |
| 2026-12-12 02:10 | 0.539 | 0.371 | p531tnw [GPU]: p531r2w + V11-TNP fine-tuned V11 in e160 (dataset casmi26-v11tnp-ckpt) |
| 2026-12-12 02:59 | 0.543 | 0.373 | p531wcap [GPU]: p531r2w + arm-b caps 15->30 (non-weak + weak) |
| 2026-12-12 03:00 | 0.543 | 0.373 | p531tnc [GPU]: p531r2w + V11-TNP fine-tune + arm-a cap 25 + arm-b caps 30 |
| 2026-12-12 19:42 | 0.543 | 0.379 | (submitted from the Kaggle website, no description) |
| 2026-12-13 04:53 | 0.531 | 0.373 | p531wcg [GPU]: wcap + arm-b V10-ratio guard 2.0 |
| 2026-12-13 05:42 | 0.531 | 0.373 | p531wc50g [GPU]: wcap + arm-b caps 50 + V10-ratio guard 2.0 |
| 2026-12-13 06:08 | 0.543 | 0.373 | p531wc50w [GPU]: wcap + arm-b weak cap 30->50 |
| 2026-12-13 06:29 | 0.531 | 0.373 | p531wcg15 [GPU]: wcap + arm-b V10-ratio guard 1.5 |
| 2026-12-13 07:23 | 0.543 | 0.373 | (submitted from the Kaggle website, no description) |
| 2026-12-14 09:10 | 0.543 | 0.371 | p531rbu [GPU]: wcu + ring-closure swap |
| 2026-12-14 09:10 | 0.543 | 0.373 | p531rb [GPU]: wcap + ring-closure swap (same formula, >=5 fewer rot bonds, CP #1) |
| 2026-12-14 09:58 | 0.543 | 0.373 | p531rb2 [GPU]: wcap + ring-closure swap, CP #1 or 2-of-4 #1 |
| 2026-12-14 10:10 | 0.543 | 0.373 | p531dpc [GPU]: wcap + arm-b deep rank-4+ 4/4 challenger, nonweak only |
| 2026-12-14 11:32 | 0.543 | 0.364 | p531hmx [GPU]: hail mary = wcu + no fused gate + no lib guard (arm b) + ring swap v2 |
