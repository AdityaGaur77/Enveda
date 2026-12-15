# CASMI26 experiment log

Public LB = about 130 molecules, so one extra rank-1 hit is worth about +0.008. Run-to-run noise is about ±0.005.

| Date (UTC) | Kernel / version | Change vs base | Public LB | Notes |
|---|---|---|---|---|
| 2026-10-03 | casmi26-base-v29 v1 | public v29 fork, **ran on CPU** (machine_shape NvidiaTeslaT4 gives no GPU) | 0.411 | ICEBERG mostly unscored on CPU |
| 2026-10-03 | casmi26-base-v29 v2 | same, T4x2 (**still CPU**: pinned CPU docker image) | 0.411 | CPU run; identical to v1 |

**CPU vs GPU:** every commit before 2026-10-03 03:30 PDT used the pinned CPU image `gcr.io/kaggle-images/python`,
so base v2, np1, pop2 and e3 are CPU runs (compare them with v1 = 0.411). From g-base on, kernels use the byod GPU image.
| 2026-10-03 | casmi26-exp-np1 v1 | + LOTUS/NPAtlas +2 pop units in engine-1 popularity re-rank | **0.401** | CPU; natural-occurrence flags HURT (-0.010) |
| 2026-10-03 | casmi26-exp-pop2 v1 | popularity weights doubled (pool 0.15→0.30, PubChem 0.25→0.50) | **0.414** | CPU; +0.003 (noise level) |
| 2026-10-03 | casmi26-e3-finalpop05 v1 | v31: popularity as 3rd re-scorer of same-formula groups in the final list, lam 0.5 | **0.397** | CPU; HURT (-0.014). Extra priors keep losing |
| 2026-10-04 | casmi26-e6-traingate04 v2 | GPU; train candidates with library max-sim < 0.4 moved behind others | **0.390** | needs GPU base to judge |
| 2026-10-04 | casmi26-e4-poolch05 v2 | GPU; clean pool channel as 3rd RRF vote, beta 0.5 | **0.391** | needs GPU base to judge |
| 2026-10-04 | casmi26-p-coco v2 | GPU probe: keep only COCONUT (non-train pool) candidates | **0.236** | biggest pot: class-2 COCONUT answers |
| 2026-10-04 | casmi26-p-poolch-coco v2 | GPU probe: clean pool channel only, COCONUT-only | **0.189** | engines beat the clean channel (0.236) |
| 2026-10-04 | casmi26-p-gen v2 | GPU probe: keep only generated (class-3) candidates | **0.015** | generation earns almost nothing |

Probe sum: library-only 0.151 + COCONUT-only 0.236 + PubChem-only 0.037 + generated 0.015 = 0.439, vs ~0.41 for the full
list, so about 0.03 is lost to mixing candidate types; the main lever is ranking within COCONUT answers.
FPNet timsTOF fine-tune pilot (kernel casmi26-ft-tims v2, local panel only, no submission): FPNet A on held-out
enveda-np-examples 0.614 -> 0.615 after 1000 steps -> 0.572 after 4000 (70% enveda-180 timsTOF batches, lr 2e-5).
Instrument fine-tuning on synthetic timsTOF chemistry does not help natural products; dropped.
FPNet natural-product fine-tune pilot (kernel casmi26-ft-np, 2026-10-04, panel only, no submission): 70% of batches from train structures that are COCONUT natural products, lr 2e-5, batch 64; plain negatives 0.614 -> 0.597 (1000 steps) -> 0.579 (4000); with 50% same-formula hard negatives 0.593 / 0.595 (2000) -> 0.575. Every fine-tune of FPNet A with this recipe lowers the panel score; the full1 version (kaggle/train_ft_full1np) was not pushed.

g-base (GPU reference) was NOT submitted on 2026-10-03 (SSL error during submit, runner logged it as done; fixed).

| 2026-10-05 | casmi26-v44-pairtail-locked-top1 (user copy of public imranarif536 v44) | GPU, ICE_BUDGET 300 s | **0.417** | submitted by the user |
| 2026-10-05 | casmi26-g-base v1 | GPU reference: v29 behaviour, full ICEBERG coverage | **0.393** | GPU base. CPU v29 = 0.411 |
| 2026-10-05 | casmi26-e5-vendor v3 | + vendor bonus (np-spec 2, bioactive 2, log vendors 1) | **0.398** | +0.005 vs g-base (noise level) |
| 2026-10-05 | casmi26-e7-alpha10 v1 | engine-2 RRF weight 0.6 -> 1.0 | **0.389** | -0.004 (noise) |
| 2026-10-05 | casmi26-e8-krr10 v1 | RRF offset 3 -> 10 | **0.394** | +0.001 (noise) |

Against g-base 0.393, e4 (0.391) and e6 (0.390) were neutral, not harmful.

v45 tests (all: engine-2 pair tail 0.15, FINAL_CLEAN=1; submitted 2026-10-06 00:28-00:30 UTC):

| Date (UTC) | Kernel / version | Change | Public LB | Notes |
| --- | --- | --- | --- | --- |
| 2026-10-06 | casmi26-v45-ice0 v1 | no ICEBERG (`ICE_GATE_TAU=-1`); GLACIER on the final list only | **0.412** | best of ours on GPU |
| 2026-10-06 | casmi26-v45-ice70 v1 | ICEBERG on the 70 lowest-lib_max molecules | **0.409** | public v44 copy 0.417 |
| 2026-10-06 | casmi26-v45-ice150 v1 | ICEBERG on 150 molecules | **0.405** | |
| 2026-10-06 | casmi26-v45-gfull v1 | ICEBERG on all + `FUSE_MODE='global'` | **0.395** | g-base (all, z fusion) 0.393 |
| 2026-10-06 | casmi26-v45-nofwd v1 | no ICEBERG, `GL_LAM=0` (no forward model at all) | **0.377** | |

Reading: **GLACIER is worth +0.035** (ice0 0.412 vs nofwd 0.377). **ICEBERG hurts, more with more coverage**:
0 mols 0.412, 70 -> 0.409, 150 -> 0.405, all -> 0.393-0.395. Global fusion does not rescue full ICEBERG.
Decision: ICEBERG off from now on (`ICE_GATE_TAU=-1`, saves ~25 min runtime); work on the GLACIER lever.
Note: with ICEBERG off, GLACIER re-scores the PubChem lists (c15) and the final fused list (c19), but NOT the engine-1
base lists (c15 skips them when ICEBERG has no scores). v46 knob `GL_BASE` adds that.

v46 tests (ice0 settings + one change; submitted 2026-10-07 00:25-00:28 UTC; compare with ice0 0.412):

| Date (UTC) | Kernel / version | Change vs ice0 | Public LB | vs ice0 |
| --- | --- | --- | --- | --- |
| 2026-10-07 | casmi26-v46-glglob v1 | `FUSE_MODE='global'` (GLACIER fused with one global scale per column) | **0.420** | +0.008, new best of ours |
| 2026-10-07 | casmi26-v46-gl2 v1 | `GL_LAM=2` | **0.398** | -0.014 |
| 2026-10-07 | casmi26-v46-glbase v1 | `GL_BASE=1` (GLACIER also on engine-1 base lists) | **0.397** | -0.015 |
| 2026-10-07 | casmi26-v46-vend v1 | e5 vendor bonus | **0.393** | -0.019 |
| 2026-10-07 | casmi26-v46-gl4 v1 | `GL_LAM=4` | **0.371** | -0.041 |

Reading: GLACIER weight curve (z fusion): 0 -> 0.377, 1 -> 0.412, 2 -> 0.398, 4 -> 0.371; keep 1. Global-scale fusion
helps GLACIER (+0.008). GLACIER on the base lists hurts. Vendor bonus hurts here (-0.019): another prior that fails.
New best config: v46-glglob (0.420). Two stacks with the promotion rule queued (v47-glob-prv18, v47-glob-pr417).

v47 tests (PubChem promotion; submitted 2026-10-08 00:27-00:29 UTC):

| Date (UTC) | Kernel / version | Change | Public LB | vs base |
| --- | --- | --- | --- | --- |
| 2026-10-08 | casmi26-v47-prv18 v1 | ice0 + (S>6 and pop>=5) or rel>250 (V18 rule) | **0.432** | +0.020 vs ice0 0.412; new best |
| 2026-10-08 | casmi26-v47-glob-prv18 v1 | glglob + V18 rule | **0.428** | +0.008 vs glglob 0.420 |
| 2026-10-08 | casmi26-v47-glob-pr417 v1 | glglob + b417 rule | **0.426** | +0.006 vs glglob |
| 2026-10-08 | casmi26-v47-pr417 v1 | ice0 + S>6 and pop>=5 (b417 rule) | **0.424** | +0.012 vs ice0 |
| 2026-10-08 | casmi26-v47-prloose v1 | ice0 + S>5 and pop>=3 | **0.420** | +0.008 vs ice0 |

Reading: promotion works (+0.020); the rel>250 trigger adds ~+0.005; looser S/pop is worse. With promotion on,
global fusion no longer helps (0.428 vs 0.432, noise). New base B = ice0 + V18 rule (0.432).
For 2026-10-09: v48-v180z (B + all v180 levers), v48-shield, v48-eng4, v48-rest (other v180 levers), v48-rel150.
v48-full (global) put on hold. The v48-v180z commit log: library shield fired on 1 of 12 visible molecules.

v48 tests (B = ice0 + V18 promotion, 0.432, + one change; submitted 2026-10-09 01:29-01:31 UTC):

| Date (UTC) | Kernel / version | Change vs B | Public LB | vs B |
| --- | --- | --- | --- | --- |
| 2026-10-09 | casmi26-v48-eng4 v1 | engine-2 seeds 4, N_ANALOG 250 | **0.432** | 0 |
| 2026-10-09 | casmi26-v48-rel150 v1 | promotion rel trigger 250 -> 150 | **0.432** | 0 |
| 2026-10-09 | casmi26-v48-shield v1 | rank-1 shields (library hit, engines agree) | **0.428** | -0.004 |
| 2026-10-09 | casmi26-v48-v180z v1 | all public v180 levers (z fusion) | **0.427** | -0.005 |
| 2026-10-09 | casmi26-v48-rest v1 | pool pop 0.25, adduct recon, alpha 0.7 if lib<0.7, formula cap, backfill | **0.423** | -0.009 |

Reading: none of the public v180 levers helps on B; "rest" (mostly pool popularity 0.25 + formula cap) hurts.

Public check 2026-10-09: most "0.433" notebooks are V18 / v180 copies. New: flexonafft 0.436 = V1.1 (obstacledeveloper:
RDKit 2026.03.3 pinned + metric-identity safe tail) + metric-identity fusion. The OFFICIAL metric now strips stereo
before tautomer canonicalisation (our src/metric.py and casmi chem.score_key do not). Measured: pool SMILES have no
stereo (old key == metric key); engine-2 COCONUT 0.8% and BIO 0.2% of stereo SMILES get a different key; PubChem tier
has no stereo. Our main process already runs RDKit 2026.03.3, so the expected gain of the metric fix for us is small.
v50 = v49 + METRIC_FUSE (c19) + METRIC_TAIL (new cell c19d; BASE_TAIL kept in c15). Local test scratchpad `test_v50.py`.
Queued for 2026-10-10 UTC: v49-join50, v50-metric, v50-metric-join, v50-stack, v50-join09.

v49/v50 tests (on B 0.432; submitted 2026-10-10 00:00-00:02 UTC):

| Date (UTC) | Kernel / version | Change vs B | Public LB | vs B |
| --- | --- | --- | --- | --- |
| 2026-10-10 | casmi26-v50-metric v1 | METRIC_FUSE + METRIC_TAIL | **0.434** | +0.002; new best (M) |
| 2026-10-10 | casmi26-v50-stack v1 | metric + join 50 + eng4 + rel150 | **0.401** | -0.031 |
| 2026-10-10 | casmi26-v50-metric-join v1 | metric + PubChem join N 50 (lib < 0.7) | **0.400** | -0.032 |
| 2026-10-10 | casmi26-v49-join50 v1 | PubChem join N 50 (lib < 0.7) | **0.397** | -0.035 |
| 2026-10-10 | casmi26-v50-join09 v1 | metric + join with lib gate 0.9 | **0.384** | -0.048 |

Reading: the public PubChem join HURTS badly on our base (with the V18 promotion), more with a wider gate. Possible
cause: our deep PubChem list is popularity-ordered (POP_LAM 0.25); the public join used PC_POP_LAM = 0. Dropped.
New base M = B + METRIC_FUSE=1 + METRIC_TAIL=1 (0.434).

Public samanyu1808 "ICEBERG where GLACIER is blind" (casmi-v14, LB 0.438) = casmi-v11 (V1.1 line, 0.433) + fused list
depth 40 -> 80 for the GLACIER re-rank (v13) + ICEBERG re-rank of the final list for molecules without [M+H]+ spectra
(v14). v51 = v50 + FUSE_N (c19) + ICE_NOGL (c15: ICEBERG only on molecules without [M+H]+, base lists untouched).
Queued 2026-10-11 UTC: v51-fuse80, v51-icenogl, v51-v14, v51-v14-eng4, v51-v14-lib (all on M).

v51 tests (on M 0.434; submitted 2026-10-11 00:34-01:16 UTC):

| Date (UTC) | Kernel / version | Change vs M | Public LB | vs M |
| --- | --- | --- | --- | --- |
| 2026-10-11 | casmi26-v51-icenogl v1 | ICE_NOGL (ICEBERG only where no [M+H]+, final + PubChem lists) | **0.443** | +0.009; new best (N) |
| 2026-10-11 | casmi26-v51-v14 v1 | FUSE_N 80 + ICE_NOGL | **0.439** | +0.005 |
| 2026-10-11 | casmi26-v51-v14-lib v1 | + SHIELD_LIB | **0.439** | +0.005 |
| 2026-10-11 | casmi26-v51-v14-eng4 v1 | + engine-2 4 seeds | **0.439** | +0.005 |
| 2026-10-11 | casmi26-v51-fuse80 v1 | FUSE_N 80 | **0.434** | 0 |

Reading: a forward-model score where GLACIER is blind is worth +0.009; FUSE_N 80 adds nothing alone and -0.004 with
ICE_NOGL. New base N = M + ICE_NOGL=1 (0.443). Leaderboard top 0.484 (2026-10-11).
v52 = v51 + FRAG_GAP_LAM (new cell c15b: public frag_rescore.py MetFrag-lite; c19 re-ranks final lists with no GLACIER
and no ICEBERG scores) + GL_NOMH (c15: GLACIER on [M+Na]+ for molecules without [M+H]+). Local test `test_v52.py`.
Queued for 2026-10-12 UTC on N: v52-frag05, v52-frag10, v52-glnomh, v52-icelam2, v52-pcbank (PC_BANK AB+full1).

v52 tests (on N 0.443; submitted 2026-10-12 00:07-00:26 UTC):

| Date (UTC) | Kernel / version | Change vs N | Public LB | vs N |
| --- | --- | --- | --- | --- |
| 2026-10-12 | casmi26-v52-frag10 v1 | FRAG_GAP_LAM 1.0 (MetFrag-lite where no simulator scores) | **0.445** | +0.002; best (O) |
| 2026-10-12 | casmi26-v52-frag05 v1 | FRAG_GAP_LAM 0.5 | **0.444** | +0.001 |
| 2026-10-12 | casmi26-v52-pcbank v1 | PC_BANK AB+full1 | **0.444** | +0.001 |
| 2026-10-12 | casmi26-v52-icelam2 v1 | ICE_LAM 2 (only no-[M+H]+ molecules have ICE) | **0.440** | -0.003 |
| 2026-10-12 | casmi26-v52-glnomh v1 | GL_NOMH (GLACIER on [M+Na]+ where no [M+H]+) | **0.437** | -0.006 |

Reading: MetFrag-lite gap re-score is a small plus; GLACIER on [M+Na]+ hurts. New base O = N + FRAG_GAP_LAM 1.0.
Queued for 2026-10-13 UTC on O (runner): v53-o-pcbank, v53-o-frag20, v53-o-alpha085 (ALPHA 0.85), v53-o-stau7
(PROMO_S_TAU 7). The user submits v53-cons-manual (N + CONS_BACKFILL) by hand as the 5th.

v53 tests (O 0.445; submitted by hand, NOT from ditygr): stau7 0.445, frag20 0.445, pcbank 0.445, cons (on N) 0.443,
alpha085 0.435.

v54 tests (on O 0.445; ditygr, 2026-10-13 01:14-01:49 UTC):

| Date (UTC) | Kernel / version | Change vs O | Public LB | vs O |
| --- | --- | --- | --- | --- |
| 2026-10-13 | casmi26-v54-allcand v1 | GL_ALLCAND (GLACIER scores singleton formulas too) | **0.445** | 0 |
| 2026-10-13 | casmi26-v54-xform05 v1 | GL_ALLCAND + GL_XFORM_LAM 0.5 (cross-formula GLACIER) | **0.445** | 0 |
| 2026-10-13 | casmi26-v54-nopair v1 | ENG_PAIR_W 0 | **0.442** | -0.003 |
| 2026-10-13 | casmi26-v54-fragall03 v1 | FRAG_ALL_LAM 0.3 (MetFrag next to GLACIER) | **0.434** | -0.011 |
| 2026-10-13 | casmi26-v54-alpha045 v1 | ALPHA 0.45 | **0.433** | -0.012 |

Reading: ALPHA 0.6 is a sharp optimum (0.45 and 0.85 both -0.01); MetFrag only helps where no simulator scores;
the pair tail helps a little. Plateau at 0.445. Next (v55, knob-only on v54 base): xform15, pair03, gl125, gl08, krr2.

v55 tests (on O 0.445; one-cell files submitted by hand ~2026-10-13 05:30-06:30 UTC, NOT from ditygr: ditygr's
2026-10-13 slots were already full and these kernels are not in the ditygr submission list, checked 15:35 UTC):

| Test | Change vs O | Public LB | vs O |
| --- | --- | --- | --- |
| v55-pair03 | ENG_PAIR_W 0.3 | 0.444 | -0.001 |
| v55-gl08 | GL_LAM 0.8 | 0.442 | -0.003 |
| v55-krr2 | KRR 2 | 0.438 | -0.007 |
| v55-gl125 | GL_LAM 1.25 | 0.435 | -0.010 |
| v55-xform15 | GL_ALLCAND + GL_XFORM_LAM 1.5 | 0.417 | -0.028 |

Reading: every knob around O is flat or worse. GL_LAM 1 is a sharp optimum (0.8 and 1.25 both lower); KRR 3 stays;
cross-formula GLACIER only works at small weight. Knob search is finished. Next lever: a better GLACIER (fine-tuned on
Enveda timsTOF spectra, all 10 test adducts), judged offline on the 250-molecule timsTOF panel before any LB slot.

GLACIER offline panel (kernel ditygr/casmi26-glacier-eval v1, 2026-10-13 23:34 UTC; 244 panel molecules with >= 2
same-formula candidates = top-30 PubChem by FPNet A+B; 195 have [M+H]+). FPNet alone MRR 0.426.

| Base checkpoint variant | covered | GLACIER-alone MRR / top-1 | fused z(FP) + l z(GL), l = 0.5 / 1 / 2 |
| --- | --- | --- | --- |
| [M+H]+, QTOF token, mean CE (= pipeline) | 195 | 0.601 / 0.441 | 0.502 / 0.529 / 0.559 |
| [M+H]+, Orbitrap token | 195 | 0.582 / 0.400 | 0.487 / 0.529 / 0.569 |
| [M+H]+, QTOF, CE 'each' (one prediction per listed CE) | 195 | **0.618 / 0.462** | 0.500 / 0.531 / 0.564 |
| [M+H]+, Orbitrap, CE 'each' | 195 | 0.602 / 0.431 | 0.484 / 0.523 / 0.567 |
| all 10 adducts, QTOF, mean (adduct rows untrained) | 231 | 0.507 / 0.338 | 0.497 / 0.524 / 0.543 |

v56 tests (on O 0.445; ditygr, UTC 2026-10-14):

| Date (UTC) | Kernel / version | Change vs O | Public LB | vs O |
| --- | --- | --- | --- | --- |
| 2026-10-14 | casmi26-v56-gleach v1 | GL_CE_MODE 'each' (panel GLACIER-alone 0.601 -> 0.618) | **0.441** | -0.004 |
| 2026-10-14 | casmi26-v56-eng1a v1 | ENG1_BANK 'full1+A' | **0.421** | -0.024 |
| 2026-10-14 | casmi26-v56-stack v1 | GL_ALLCAND + PC_BANK 'AB+full1' + PROMO_S_TAU 7 | **0.445** | 0 |
| 2026-10-14 | casmi26-v56-stack-each v1 | stack + GL_CE_MODE 'each' | **0.440** | -0.005 (vs stack) |
| 2026-10-14 | casmi26-v56-icelam05 v1 | ICE_LAM 0.5 | **0.437** | -0.008 |

Reading: CE 'each' hurts twice (-0.004, -0.005) although the panel liked it; ENG1_BANK full1+A hurts badly (the
engine-1 ranker was trained on full1 features); the stack of ties stays a tie; ICE_LAM 1 is an optimum (0.5 -> 0.437,
2 -> 0.440). Every non-model change is now flat or worse: only a better model (fine-tuned GLACIER) can move the score.

GLACIER fine-tune v1 (kernel ditygr/casmi26-glacier-ft v1, done 2026-10-14 02:08 UTC): 6,628 steps, 100k items
(~0.4 epoch of 264k Enveda-180 spectra), lr 3e-5 cosine, 7 decoys (4 hard), InfoNCE tau 0.05 + cosine spec loss,
breakpoint decoder frozen; 14.4 items/s on one T4 (CPU featurisation bound, 4 workers), 4.7 GB GPU memory.
Train top-1 vs decoys 0.72 -> 0.82.

| Eval | base | ft step 2855 | ft step 5444 (best.pt) | ft final 6628 |
| --- | --- | --- | --- | --- |
| val ALL (499 held-out Enveda structures) | 0.756 | 0.871 | 0.875 | 0.877 |
| val [M+H]+ / [M-H]- / formate / [M+Na]+ | 0.887 / 0.612 / 0.389 / 0.413 | 0.935 / 0.806 / 0.792 / 0.489 | 0.930 / 0.825 / 0.805 / 0.516 | 0.935 / 0.821 / 0.805 / 0.519 |
| panel [M+H]+ GLACIER alone | 0.601 | 0.571 | 0.575 | 0.562 |
| panel [M+H]+ fused l=1 / l=2 | 0.529 / 0.559 | 0.527 / 0.565 | 0.531 / 0.568 | 0.531 / 0.569 |
| panel all adducts fused l=1 / l=2 (231 covered) | 0.524 / 0.543 | 0.525 / 0.566 | **0.540** / 0.573 | 0.537 / 0.572 |
| panel [M+H]+ CE each fused l=1 / l=2 | 0.531 / 0.564 | | | 0.536 / 0.582 |

GLACIER fine-tune v2 (kernel ditygr/casmi26-glacier-ft2 v1, done 2026-10-14 ~08:20 UTC): v1 data with the Enveda rows
on their own instrument slot ('Unknown' = timsTOF) + 52,970 NP-like (RDKit NP-likeness > 0) Orbitrap/QTOF library
spectra in the 10 adducts (x3 oversampled); structure-grouped batches + feature cache; 300 min, 21,626 steps, 227k items,
14 items/s. Val split here = 350 timsTOF + 350 library structures (held out).

| Eval | base | v2 step 6111 | v2 step 12363 | v2 step 18576 (best.pt) | v2 final 21626 |
| --- | --- | --- | --- | --- | --- |
| val tims ALL / [M+H]+ / [M-H]- / formate | 0.740 / 0.900 / 0.625 / 0.449 | 0.860 / 0.938 / 0.827 / 0.811 | 0.861 / 0.936 / 0.818 / 0.875 | 0.866 / 0.932 / 0.829 / 0.875 | 0.866 / 0.933 / 0.831 / 0.875 |
| val lib ALL / [M+H]+ / [M-H]- | 0.485 / 0.613 / 0.438 | 0.554 / 0.622 / 0.548 | 0.566 / 0.649 / 0.531 | 0.579 / 0.645 / 0.561 | 0.571 / 0.640 / 0.558 |
| panel [M+H]+ GLACIER alone | 0.601 | 0.605 | 0.589 | 0.597 | 0.601 |
| panel [M+H]+ fused l=1 / l=2 | 0.529 / 0.559 | 0.538 / 0.578 | 0.534 / 0.578 | 0.531 / 0.578 | 0.529 / 0.581 |
| panel all adducts fused l=1 / l=2 | 0.524 / 0.543 | 0.539 / 0.584 | 0.537 / 0.581 | **0.549 / 0.591** | 0.546 / 0.593 |

Final extras: all adducts + CE 'each' fused 0.547 / 0.596; all adducts with the QTOF slot instead of 'Unknown' 0.545 / 0.591.
Reading: v2 removes v1's NP regression ([M+H]+ GLACIER-alone back to the base level) and keeps the timsTOF gains;
all-adduct fused panel 0.540 (v1) -> 0.549 (v2). v2 is the checkpoint for the LB.

Fine-tuned GLACIER on the LB (on O 0.445; ditygr, UTC 2026-10-15):

| Date (UTC) | Kernel / version | Change vs O | Public LB | vs O |
| --- | --- | --- | --- | --- |
| 2026-10-15 | casmi26-v57-ft2-mh v1 | ft v2 GLACIER ([M+H]+, 'Unknown' slot) | **0.441** | -0.004 |
| 2026-10-15 | casmi26-v57-ft2-nomh v1 | ft v2 + all adducts where no [M+H]+ | **0.441** | -0.004 |
| 2026-10-15 | casmi26-v56-ft-all v1 | ft v1 + all adducts everywhere | **0.439** | -0.006 |
| 2026-10-15 | casmi26-v57-ft2-all v11 | ft v2 + all adducts everywhere | **0.437** | -0.008 |
| 2026-10-15 | casmi26-v58-ens-ft2 v1 | GLACIER ensemble: mean of stock and ft v2 scores ([M+H]+), GL_ENS 'raw' | **0.452** | **+0.007, new best (P)** |

Ensemble follow-ups (on P 0.452; ditygr, UTC 2026-10-16):

| Test | Change vs P | Public LB | vs P |
| --- | --- | --- | --- |
| v59-ens-blind | + ft v2 GLACIER (all adducts) for molecules without [M+H]+ | **0.453** | +0.001, new best (Q) |
| v58-ens-z | mean of per-molecule z instead of raw | 0.452 | 0 |
| v58-ens-w2 | stock weight 2 | 0.452 | 0 |
| v58-ens-w05 | stock weight 0.5 | 0.452 | 0 |
| v58-ens-ft1 | partner ft v1 instead of ft v2 | 0.447 | -0.005 |

Members trained 2026-10-16 (ditygr kernels, 300 min each; best.pt by panel all-adduct fused):
ft2b (v2 recipe, seed 1, lr 4e-5, NP x2): val tims 0.863 / lib 0.561; panel [M+H]+ GLACIER-alone 0.601, all-adduct fused
0.546 (best.pt = step 17662). ft4 (Enveda only, 'Unknown' slot, seed 2): val tims 0.872 / lib 0.521; panel [M+H]+
GLACIER-alone 0.564-0.580 (like ft v1, a weak partner). Queued for UTC 2026-10-17 on Q: v60-q-ft2b, v60-q-ft2b-snap,
v60-q-snap2, v60-q-ft2b-ft4, v60-q-gl125.

Reading: the ensemble is flat in weight and averaging mode; ft v2 (Enveda + NP library, own timsTOF slot) is a much
better partner than ft v1 (Enveda only). More v2-like members are the next lever (ft2b, ft6, ft7).

Reading: the fine-tuned GLACIER alone does not transfer to the LB (all four below O), but AVERAGED with the stock
GLACIER it gives 0.452 (new best, config P = O + GL_CKPT ft2 + GL_INSTR 'Unknown' + GL_ENS 'raw', base v58). The two
models make different errors. Earlier reading: alone it does not transfer, although held-out timsTOF val
(0.74 -> 0.87) and the panel (0.524 -> 0.549 all-adduct fused) improved. Offline GLACIER metrics have now mispredicted
the LB twice (CE 'each' too). Negative-mode coverage (nomh) is neutral; adding non-[M+H]+ spectra for [M+H]+
molecules (all) hurts. Possible reasons: the z-fusion weight GL_LAM 1 is tuned to the stock score distribution;
the stock model's MassSpecGym knowledge of known natural products matters for the hidden class-2 answers.

Caveat: all 248 panel molecules have public spectra (riken 233, gnps 219, mona 218, massbank 197), so base GLACIER
(MassSpecGym = MoNA/MassBank/GNPS) has likely seen the panel answers; the panel favours the base checkpoint. The
held-out Enveda val is the honest generalisation test (timsTOF, structures unseen by both), but drug-like.
Queued for UTC 2026-10-15 on v56/O: v56-ft-mh, v56-ft-nomh, v56-ft-all, v56-ft-all-each.

Held-out Enveda-180 val (truth + 16 decoys, base): [M+H]+ 0.887 (297), [M-H]- 0.612 (153), formate 0.389 (27),
[M+Na]+ 0.413 (18). Reading: CE 'each' is a small plus -> LB test v56-gleach (queued for 2026-10-14 UTC); the
Orbitrap token is not; untrained adduct rows hurt, so negative-mode coverage needs the fine-tune.

v48 = v47 + public Apex v180 (0.428) levers as knobs (see HANDOFF section 0). Queued for 2026-10-09 UTC: v48-full
(global fusion + V18 promotion + all v180 levers), v48-v180z (same, z fusion).

v47 tests (ice0 settings + PubChem promotion from public b417 / V18; queued for 2026-10-08 UTC): v47-pr417
(S>6, pop>=5), v47-prv18 (+ rel>250), v47-prloose (S>5, pop>=3). Public notebooks with these rules reach ~0.42.

**ICEBERG coverage (2026-10-04 analysis).** ICEBERG scores molecules in lib_max order (lowest first) until its time
budget ends. CPU: 2.1 predictions/s -> 5400 s covers ~80 molecules; GLACIER on CPU (12/s) covers ~all. Public v44 on GPU
with a 300 s budget: ICE on ~70 molecules, GLACIER on all (final-list step). Our GPU runs with 5400 s: ICE on ALL
molecules -> e4/e6 ~0.39 vs ~0.41 for every partial-ICE run. Hypothesis: ICEBERG re-scoring of the other ~330
molecules hurts. g-base (v29 on GPU, full ICE) tests it. The public v44 "top-1 lock" cell keys on the visible-test
molecule ids (train examples), so it cannot add value on the hidden test. Public v44 also drops the PubChem-list
popularity prior and adds an engine-2 pair-LambdaRank tail (weight 0.15, top-1 kept).

| — | casmi26-e5-vendor v1 | v34: PubChem vendor bonus (np-spec 2, bioactive 2, TCM 2, log vendors 1, pop units) in all priors | queued | panel: truths 80% np-spec vs 4.6% of look-alikes |
| — | casmi26-e6-traingate04 v1 | v33: train candidates with library max-sim < 0.4 moved behind the others | queued | |
| — | casmi26-p-coco v1 | probe: final lists keep only COCONUT (non-train pool) candidates | queued | measures class-2 COCONUT share x MRR |
| — | casmi26-p-poolch-coco v1 | probe: clean pool channel (FPNet A+B + 0.25 pop) only, COCONUT-only | queued | compare with p-coco: is the engine-1 ranker hurt by leaky features? |
| — | casmi26-e4-poolch05 v1 | v32: clean pool channel as 3rd RRF vote, beta 0.5 | queued | |
| — | casmi26-p-gen v1 | probe: final lists keep only generated (class-3) candidates | queued | measures class-3 generation value |

Queue: `kaggle/queue.json`, runner `python kaggle/tools/queue_runner.py [minutes]`, log `kaggle/queue.log`.

Known public probes: library-only 0.151 (class 1 ~16%), PubChem-only channel alone 0.037.

## Bases
- `kaggle/nb_src/v29`: public v29 cells.
- `kaggle/nb_src/v30`: v29 + one CFG knob cell (`c02b.py`) + output cleanup cell (`c21.py`).
- `kaggle/nb_src/v31`: v30 + `FINAL_POP_LAM` (final-list popularity re-scorer) + `FINAL_FILTER` probe switch.
- `kaggle/nb_src/v32`: v31 + clean pool channel (`c08b.py`; knobs `POOLCH_BETA`, `POOLCH_POP_LAM`, `FINAL_SOURCE`).
- `kaggle/nb_src/v33`: v32 + train-candidate library gate (`c19a2.py`; knob `TRAIN_GATE_TAU`). Panel: only 1.2% of
  true class-1 molecules have library max-sim < 0.4, while 25% of wrong train candidates do.
- `kaggle/nb_src/v34`: v33 + vendor bonus knobs `VEND_W_*` using private dataset `ditygr/casmi26-vendor-flags`
  (built by `work/build_vendor_flags.py` from PubChem SID-Map + source table). Panel conditional-logit weights relative
  to FP z: pop 0.24/unit, np-spec 0.45-0.53, bioactive 0.37-0.55, TCM 0.45, log vendors 0.3, HMDB/NPAtlas ~0.
- `kaggle/nb_src/v45`: v34 + public-v44 levers as knobs: `ICE_MAX_MOLS` (ICEBERG only on the N lowest-lib_max
  molecules; others keep None scores so GLACIER still re-scores the final list), `ICE_GATE_TAU` (ICEBERG only below this
  lib_max), `ENG_PAIR_W` (engine-2 pair-LambdaRank tail, new cell `c05b.py`), `FINAL_CLEAN` (new cell `c19c.py`).
  Queued for 2026-10-06 UTC: v45-ice70, v45-ice0, v45-nofwd (no ICEBERG, GLACIER weight 0), v45-ice150,
  v45-ice70-nopair (e9-topn100 and e10-iceoff on hold).
- Build: `python kaggle/tools/make_exp.py <name> --base v31 [--push] KEY=VALUE ...`

UTC 2026-10-17 (on Q 0.453; ditygr): v60-q-gl125 **0.456 (new best, R = Q + GL_LAM 1.25)**, v60-q-snap2 0.453,
[line removed for the public release: account or credential note]
q-ft6 0.452, q-ft6-ft5 0.451, q-ft5 0.450, q-v2fam 0.449, q-all 0.445. Reading: extra GLACIER members do not help
(stock + ft v2 is the best pair); with the averaged scores a higher GLACIER weight now helps. Next: GL_LAM 1.5 / 1.75 / 2.

FIORA panel check (2026-10-18, local CPU, no LB slot; analysis/fiora/*.py, work/fiora/): open FIORA OS v1.0.0 (MSnLib v7,
HCD; [M+H]+ / [M-H]-) zero-shot on the 248-molecule timsTOF panel, top-30 same-formula PubChem candidates, entropy sim.

| Setting (195 molecules with [M+H]+) | MRR | top-1 |
| --- | --- | --- |
| FP (A+B) alone | 0.425 | 0.267 |
| FIORA [M+H]+ alone | 0.256 | 0.113 |
| GLACIER ensemble alone (stock + ft2, raw mean) | **0.659** | 0.508 |
| FP + 1.25 GLACIER ens (= config R fusion) | 0.572 | 0.395 |
| R + 0.25 FIORA [M+H]+ | 0.574 | 0.400 |
| R + 0.25 FIORA [M+H]+ and [M-H]- | 0.583 | 0.415 |
| FP + 1.25 x 3-member raw mean (stock, ft2, FIORA) | 0.565 | 0.400 |

22 molecules without [M+H]+ but with [M-H]-: FP 0.505, FP + 0.5 FIORA 0.523. CE as NCE (eV x 500 / m/z) is worse
than eV (60 molecules: [M+H]+ 0.196 vs 0.229). Reading: FIORA zero-shot is far weaker than GLACIER on timsTOF; at
best +0.01 on the panel (noise level, panel and LB often disagree). Not worth packaging for an LB test. Side
finding: on the panel GLACIER alone beats FP + GLACIER by 0.09 (the user's GL_LAM 1.5 / 1.75 / 2 LB tests probe this).

[line removed for the public release: account or credential note]

| Test (base) | Change | LB | vs base |
| --- | --- | --- | --- |
| v60-q-gl15-snap2 (Q) | GL_LAM 1.5 + ft2 last.pt as 3rd member | **0.461** | **new best (S)** |
| v60-q-gl125-snap2 (Q) | GL_LAM 1.25 + ft2 last.pt member | 0.460 | |
| v60-q-gl15 (Q) | GL_LAM 1.5 | 0.459 | |
| v60-q-gl175 (Q) | GL_LAM 1.75 | 0.451 | |
| v60-q-gl2 (Q) | GL_LAM 2 | 0.434 | |
| v60-r-alpha065 (R 0.456) | ALPHA 0.65 | 0.460 | +0.004 |
| v60-r-mu010 (R) | POOLPOP_MU 0.10 | 0.457 | +0.001 |
| v60-r-fuse60 (R) | FUSE_N 60 | 0.456 | 0 |
| v60-r-noice (R) | ICEBERG fully off | 0.456 | 0 |
| v60-r-krr4 (R) | KRR 4 | (not reported) | |

Reading: GL_LAM optimum 1.5 (1.75 / 2 fall fast); the ft2 last.pt member now helps at the higher GL_LAM; ALPHA 0.65 helps.
ft3 (ditygr/casmi26-glacier-ft3 v2, fragment-decoder fine-tune from ft2, 19,716 steps, 0 NaN losses): its own panel eval
is below its start (ft2) at every checkpoint: [M+H]+ GLACIER-alone 0.597 -> 0.527-0.576; all-adduct fused (l=1)
0.549 -> 0.533-0.538. The MAGMa fragment loss hurts the intensity head. ft3 dropped; no LB test.
Next (built, state manual, on S): v60-s-a065, v60-s-a07, v60-s-a065-mu010, v60-s-a065-gl14, v60-s-a065-gl16.

MIST panel check (2026-10-18, local CPU; analysis/msgpt/panel_mist.py; MS-GPT release mist_nplib1.pt, NPLIB1-trained,
[M+H]+ only; own subformula annotation; candidate score = cosine / Bernoulli log-lik of Morgan r2 4096 vs MIST posterior).
106 of 248 panel structures are in NPLIB1 train ("SEEN", leaky) -> judge on UNSEEN only.

| Group | FP alone | MIST cos alone | R (FP + 1.25 GL ens) | R + 0.5 MIST | R + 1 MIST | R + 2 MIST cos |
| --- | --- | --- | --- | --- | --- | --- |
| UNSEEN (n 102) | 0.391 | **0.687** | 0.534 | 0.600-0.617 | 0.656-0.661 | **0.700** |
| SEEN (n 93, leaky) | 0.463 | 0.820 | 0.615 | 0.693-0.701 | 0.737-0.753 | 0.771-0.782 |

Reading: MIST (NPLIB1) is a far better fingerprint model for natural products than FPNet A+B on the honest part (+0.30
alone) and adds +0.17 to the R-style fusion. Biggest panel gain seen so far -> port to Kaggle (base v64) and LB-test.

MS-GPT language model on the panel (2026-10-18, local CPU; analysis/msgpt/panel_lm.py; ms_gpt_mlm.pt + NPLIB1 adapter,
5 density-calibrated queries 0.062-0.292 from the mean NPLIB1 MIST posterior, candidate SAFE log-likelihood, log-mean-exp
over queries; 102 UNSEEN molecules): LM alone 0.569 (top-1 0.461); R 0.534; R + 2 MIST 0.700; R + 2 MIST + 1 LM (per
token) 0.721 (+0.021), + 0.5-2 LM 0.714-0.721. Reading: the LM adds a little on top of MIST; port only after MIST is
confirmed on the LB (150M model; needs SAFE/transformers/peft wheels on Kaggle).

LB 2026-10-18/19 (on S 0.461). Submitted from ditygr: v64-s-mist2 0.411, v64-s-mist05 0.445, v64-s-mist2-gl1 0.405
[line removed for the public release: account or credential note]
v63-s-hi2 0.443, hi3 0.418, hi5 0.406, hi3-lo1 0.417, hi3-t07 0.431; v60-s-a065 0.457.
Reading: more spectral re-scoring beyond S hurts on the LB, whatever the gate (MIST at any weight, GLACIER weight for
weak-library molecules). The 248-molecule panel predicted the opposite every time (bare FPNet baseline, popular truths,
MIST leak) -> the panel is NOT a valid proxy for re-scorer weights.
Validation check on sim0 (full pipeline on held-out molecules, rank_rows re-ranked offline with gl_fuse.rerank_multi):
GL_LAM curve on the np subset peaks at 1.25 (0.753) and falls at 2-3, like the LB; MIST on the Enveda-180 subset (never in
NPLIB1) falls 0.812 -> 0.543 with weight, like the LB; on np (many in NPLIB1) it rises (leak). -> the full-pipeline sim
(non-leaky subsets) tracks the LB; use it (sim1..5 for more molecules) before spending LB slots on re-scorers.

Big-idea research 2026-10-18 (offline, no LB slot):
- Error anatomy (sim0, full pipeline): 96% of misses rank a SAME-formula isomer first; 101 of 124 candidates above the
  truth share its formula; a formula oracle adds ~0.01. -> the problem is isomer ranking, not formulas.
- Test-set molecular network (NAP / ZODIAC idea: compounds of one sample are related; our pipeline links each test
  molecule only to the library, never to the other test molecules). analysis/network/panel_nap.py on the 198 Enveda
  example molecules with [M+H]+: truths of spectral neighbours are close relatives (Tanimoto > 0.5) in 37% (modcos > 0.6)
  / 43% (> 0.7) / 59% (> 0.8) of pairs vs 0.4% for random pairs; 100/198 molecules have a neighbour > 0.6.
  Rerank (candidate bonus = similarity to the neighbours' PREDICTED top-3): panel all 0.572 -> 0.594 (th 0.6, beta 1),
  molecules with neighbours 0.556 -> 0.599 (oracle 0.617); beta 2 hurts. sim0 alone (117 molecules, only 10 with a
  neighbour, np split over 6 shards): neutral to slightly negative -> judge on the joined sim shards (all 6) next.
- Rejected: formula scoring (4% of errors), FIORA (weak), MS-GPT LM (+0.02 on panel, big port, panel unreliable),
  CSI:FingerID / SIRIUS web services (internet off), ensembling public E006-family pipelines (same ancestors, low
  diversity), new COCONUT (1% new keys).

Sim shards 1 and 2 (2026-10-18; Kaggle marked them 'Notebook Threw Exception' but logs have no error and all outputs
exist: sim1 SIM MRR 0.710, sim2 0.728). Joined sim0-2 (348 molecules, 119 np):
- GL_LAM curve: np 0.689 / 0.693 / 0.689 / 0.693 / 0.697 at 1 / 1.25 / 1.5 / 2 / 3; all 0.721 -> 0.740 rising to 3.
  The LB falls after 1.5 (2 -> 0.434) -> with more molecules the sim does NOT reproduce the LB GL curve (sim0 alone did
  by chance). The sim is not a reliable judge for re-scorer weights either.
- Test-set network rerank (neighbours' predicted top-3, base = GL 1.5 order): every setting flat or worse
  (th 0.6: all 0.734 -> 0.653-0.708; th 0.8: 0.727-0.735). 91/303 molecules have a neighbour > 0.6. Dropped.

v65 sims (all 6 shards, 693 molecules, 36.6k engine-1 rows x 252 features; work/out_v65-sim0..5, joined
work/out_v65_eng1_all.parquet). Leak / shortcut found: the old engine-1 ranker scores 0.960 on np class-2 while the best
single honest feature (FPNet D view) scores 0.602. Cause: in the sim the hidden truth is a TRAIN structure whose spectra
were removed -> it is the only 'library structure with no library spectra' among the candidates in 76% of np molecules
(48% e180, 72% lib). A real class-2 answer is never a train structure, so this pattern never occurs on the hidden test;
the public rankers (engine 1 trained on such sims, engine 2 on megayak sims 'structure kept in the pool') likely learned
this shortcut. Fix: base v66 = v65 + SIM_DETRAIN (c10: hidden structures get train_sid -1 / src 2 in work/pool_meta;
620 rows; tested locally). Notebooks kaggle/v66-sim0..5 (S settings + ENG1_BANK 'A' + ENG1_DUMP 60 + SIM_DETRAIN 1).
Plan: on the v66 rows, measure the old ranker without the shortcut, train a new ranker (grouped CV, np first) and deploy
it if it clearly wins.

v66 sims (2026-10-19; all 6 shards, work/out_v66-sim0..5, joined work/out_v66_eng1_all.parquet). SIM_DETRAIN ran (620
pool rows) but changed nothing measurable: final sim MRR 0.7294 (= v65), old ranker on np/c2 still 0.960 -> the
'orphan train structure' story was wrong; more likely the old engine-1 ranker was trained on sims of these same
molecules (memorised). Fresh LightGBM ranker, 5-fold grouped CV on the 693 molecules: all inputs 0.875 on np/c2;
+ popularity 0.951 (np-example truths are popular). GLACIER as ranker inputs (raw, within-formula z, rank) 0.948 vs
fixed GLACIER fusion after the ranker 0.940-0.954 -> no gain either way. The rows are near ceiling (truths popular, the
candidate lists come from the old ranker's top 60), unlike the LB (0.46): the ranker-retrain idea cannot be validated
offline and shows no gain. Not deployed.

LB 2026-10-19 (all on S 0.461): v67-s-nr1 0.441, v67-s-nr2 0.446, v67-s-nr2w05 0.452 (new engine-1 ranker: worse the
more weight it gets -> dropped); v64-s-pc1 0.457, v64-s-pc2 0.453 (MIST re-orders the PubChem list), v64-s-krr4 0.456,
v64-s-a055 0.455, v64-s-eng4 0.455 (user-reported). Every change around S since 2026-10-18 is within -0.02..0;
S 0.461 stays the best. The ditygr copies of eng4 / a055 (submitted 2026-10-19) are duplicates.

Phase 1 fair sims (2026-10-19/20; base v69: SIM_SRC np, ENG2_FAIR (megayak leak-free FPNets + no np rows), engine-1
ranker = newranker_npfree, ENG1_BANK A; 3 shards, 234 np molecules; work/out_v69-fair0..2): SIM MRR 0.601 / 0.686 /
0.575 (class 2: 0.556 / 0.635 / 0.533). Calibration vs known LB (offline re-fusion of rank_rows, bootstrap 90% CI):
GL weight 1 / 1.25 / 1.5 / 1.75 / 2 / 3: sim 0.603 0.610 0.620 0.624 0.631 0.650 (keeps rising; LB peaks 1.5, 2 -> 0.434);
ALPHA 0.45 / 0.55 / 0.6 / 0.65: 0.669 0.633 0.620 0.611 (LB: 0.55 and 0.45 lose); KRR 2 / 3 / 4: 0.660 0.620 0.605 (LB: 2
loses). Only KRR 4 < 3 and GL 1.5 > 1.0 match. -> the fair sim does NOT reproduce the LB: it prefers more GLACIER and less
engine 2 everywhere. Likely cause: the example molecules are not like the hidden ones (truth popularity in rank_rows is
NaN, so the popularity split could not be tested). Phase 1 failed as a judge.

LB probes 2026-10-20 (on S 0.461): engine 1 only (ALPHA 0; engine 2 only fills behind) 0.397; engine 2 first (ALPHA 100)
0.405. Each engine alone ~0.40; the 2-list fusion gives +0.06 -> the engines' errors differ; more independent lists may
add more. Base v70 = v64 + ENG2B_W: engine 2 runs a 2nd time with megayak's leak-free FPNets (CASMI_ENG2_FPSET) and its
list joins the metric-identity RRF as a 3rd list (unit test: weight 0 = identical order). Queued (runner, ditygr):
v70-s-e2b06, v70-s-e2b03, v70-s-e2b10.

LB 2026-10-20 (on S 0.461): v70-s-e2b03 0.444, e2b06 0.445, e2b10 0.446 -> the 3rd list (engine 2 with megayak FPNets)
costs ~0.016 at every weight. Flat in the weight -> likely not the votes but the NEW candidates it brings: GLACIER scores
the candidate union before the fusion (ICE_UNION), so engine-2b-only candidates enter the top 40 without GLACIER scores.
Possible fix to test: votes-only 3rd list (only re-weight candidates already in the engine-1 / engine-2 lists).

Submitted 2026-10-21 00:04 UTC (ditygr): v71-s-vote03, v71-s-vote06 (3rd list votes only; commits clean, ENG2B ran).
LB 2026-10-21: v71-s-vote03 0.444, vote06 0.445 = identical to v70 (0.444 / 0.445) -> new candidates were not the cause;
the 3rd list's votes themselves cost ~0.016 (engine 2 with megayak FPNets is a weaker copy of engine 2, not an independent
view). Multi-list idea dropped. Best stays S 0.461.

LB 2026-10-22 (S 0.461; public 0.464 = amrkhalid124/casmi26-upstream-data-v16): **p464-gl10 0.469 (NEW BEST** = their
notebook + our GLACIER ensemble stock+ft2 best+ft2 last, GL_LAM 1.0), p464-gl15 0.467 (GL_LAM 1.5). On our pipeline (v73,
S + one 0.464 addition): all (e2r2+plite+pv8+pc) 0.466, plite 0.463, e2r2 0.457, an20 0.455; CL1 3rd list cl03 0.457,
cl06 0.460 (CL1 does not help). Reading: our fine-tuned GLACIER adds +0.005 to their pipeline; their pipeline prefers
GL_LAM 1.0 (ours 1.5); rank-2 overlay hurts ours (-0.004); 20 analog parents hurts (-0.006). pv8 and pc alone not scored.
Next built: p464-gl075 (GL_LAM 0.75), p464-gl10-nor2 (rank-2 overlay off), v73-s-nor2 (plite+pv8+pc, no e2r2).

LB 2026-10-23 (best 0.469 = p464-gl10): p464-gl10-blind 0.469 (= same; our ft2 blind scoring adds nothing on their
base), p464-gl10-nor2 0.467 (their rank-2 overlay HELPS their base, keep it), p464-gl075 0.453 (GL_LAM 0.75 much worse);
GL_LAM curve on p464: 0.75 0.453 | 1.0 0.469 | 1.5 0.467 -> next p464-gl125. Our pipeline line: v73-s-nor2 0.465,
all 0.466, plite 0.463, pc 0.460, pv8 0.457 -> our pipeline plateaus at 0.466; build on p464 from now on.

LB 2026-10-24: **p464-gl125 0.470 (NEW BEST**, GL_LAM 1.25), p464-gl10-pair15 0.468 (engine-2 pair tail: no gain on their
base). GL_LAM curve on p464: 0.75 .453 | 1.0 .469 | 1.25 .470 | 1.5 .467 (flat top, 1 molecule = ~0.008). Next built:
p464-gl125-a065 (ALPHA 0.65 on the new best).

Organism co-occurrence prior (2026-10-24, analysis/organism/panel_genus.py, panel 244, LOTUS genus/family table): panel
truths share genera far more than random LOTUS structures (194 vs 100 of 244), and the bonus lifts the panel 0.544 ->
0.76. BUT the controls explain all of it: 81% of truths vs 14% of other candidates have ANY LOTUS link; "number of
LOTUS genera" alone gives 0.783 and random-source weights 0.728. So it is the generic "known natural product" prior
(which failed on the LB before: v28-era LOTUS/NPAtlas 0.401, their NP bonus +0.000), not a test-specific signal. The
panel is biased toward well-documented NPs -> cannot judge priors. DROPPED.

Forum research 2026-10-24 (kaggle discussion, read in Chrome): LB top 0.504 (Oleksandr Parfionov), 0.499, 0.498; we ~21st
(0.470). Key facts: (1) public LB ~130 molecules -> SE of a DIFFERENCE between 2 submissions ~0.016; one molecule ~0.0025
(Udam Liyanage, "Lessons from ~30 submissions"). Most of our +-0.01 knob results are noise. (2) Their method: same-formula
ISOMER PANELS (truth + top first-stage rivals) built from several libraries (gnps, riken, mona+msdial, massbank, np-examples),
change must hold on all held-out panels; panel gain x share of isomer-limited molecules (~1/3) minus overlap = LB gain;
offline gains < ~0.03 never visible on LB. (3) Structure-aware evidence (in-silico fragmentation) is where gains are;
MetFrag-lite parsimony tweaks (2-bond cleavage x0.6, linear intensity, 0.005 Da, H shift -2..+3) = +0.023 held out.
(4) MS2 keeps peaks to precursor+2 Da: M+1/M0 gives carbon count +-25% for ~41% of molecules, +0.011 only. (5) Curated
NP DB flags look great on holdouts and hurt on LB (same as ours). (6) MarvinTMB (top 10): no extra data needed. (7) Host:
NIST banned. Data page: test = timsTOF, ~400 molecules, classes 1/2/3 hidden mix.

Isomer bench (2026-10-24, analysis/isobench/, 1,475 molecules: gnps/riken/mona/msdial/massbank 250 each + enveda-np 225;
rivals = 30 best-documented same-formula PubChem-tier structures). MRR ALL: pop 0.514, metfrag 0.378 (forum cfg) > base
0.348 on all 6 libs, glacier (stock+ft2 mean) 0.554 (> either member on most libs, matches LB). Fusions: pop+1.5g 0.697,
+0.5 metfrag 0.710 (+0.014; -0.003 enveda, -0.005 riken) -> MetFrag-for-all not worth a slot. Enveda panel is pop-easy
(pop alone 0.81, others 0.25-0.57).
Learned isomer scorer (ltr_bench.py, LightGBM LambdaRank, leave-one-library-out): +0.070 ALL [0.056, 0.085] BUT -0.031 on
enveda-np (0.925 -> 0.894); controls: LTR without GLACIER +0.10 except enveda -0.016; LTR pop+glacier only also loses on
enveda (0.928 -> 0.889). The gain is mostly re-weighting popularity (truth popularity differs by library), not a new
signal; it hurts on the most test-like library -> NOT shipped. Leak guard: molecules whose truth is missing from the
tier dropped (the only candidate without a pop value).

Isotope carbon count (2026-10-24, analysis/isotope/carbon_from_m1.py, 20,000 Enveda-180 timsTOF [M+H]+ spectra): only
24% usable (M0 >= 30% of base peak and M+1 visible); estimate within 25% for 72% of those, median error 2.5-3 carbons.
Rival formulas inside the mass window differ by a few carbons and 98% of errors are same-formula isomers -> DROPPED.
avazaku evidence lab (copy of guhongbin v498 0.465) and lavinwins top-1 protection (0.466 vs 0.465): nothing new.

Bench 2026-10-25: ft8 (ft2 recipe, seed 3, 9 h) alone 0.547 vs ft2 0.540; as a 3rd member stock+ft2+ft8 0.7107 vs
stock+ft2 0.7082 (+0.003, enveda -0.001) -> p464-gl125-ft8 NOT submitted. GLACIER ft2 on ALL adducts: +0.027 overall but
only +0.004 on molecules that have [M+H]+ and other adducts; the gain is the no-[M+H]+ molecules, which p464-gl10-blind
already covered on the LB (0.469 = same) -> not submitted. Stock ICEBERG (91 RIKEN molecules): alone 0.546 vs GLACIER
0.567; base + 0.5-1.0 ICE +0.016/+0.018 -> Enveda check running.
GLACIER per collision energy (merged-CE spectra scored as the merge of one prediction per CE): 0.7072 vs mean-CE 0.7082
(enveda 0.9241 vs 0.9248; merged-CE molecules 0.960 vs 0.967) -> no gain, current mean-CE kept.
Stock ICEBERG on the bench (2026-10-25): Enveda 191 molecules: alone 0.667 vs GLACIER 0.759; base 0.940 -> +0.5 ICE
0.941 (+0.001, 95% -0.009..+0.012), +1.0 ICE 0.932 (-0.008); RIKEN 91: +0.016 / +0.018 (95% includes 0, 11-13 better vs
12-16 worse). -> p464-gl125-iceall NOT submitted; ICEBERG fine-tune (option 5) not justified. Note: the Enveda part is
near its ceiling (0.94, popularity-easy), so the bench has little room to show gains on the most test-like library.

Class 3 first look (2026-10-25): 88 bench truths missing from the PubChem tier (73 GNPS). Nearest OTHER training structure:
median Tanimoto 0.77, 97% >= 0.5 (in-tier truths: median 0.71). Formula change vs that relative: 16 same formula, 41
within 1-2 heavy atoms, 20 within 3-6, 11 more; top changes +CH2 (9), same formula (7), -C2H4, -O, -CH2O, -C8H16, -CH2,
+O, NH-for-O. Mostly homolog / small-edit variants (GNPS series) -> an analog-edit generator could reach many; caution:
hidden class 3 = Enveda dark NPs, maybe more novel. p464-gl125 v2 pushed to ditygr (best, with cleanup) for auto-submit.
Class 3 generator reach (analog oracle = nearest OTHER training structure, engine-1 derive() max 2 steps): current
rules 14% (12/88); + 2 chain rules (insert / remove a non-ring CH2) 28% (25/88). Most misses: no rule pair matches the
mass change. Next: more rules, realistic spectral analogs, ranking of generated products, then engine-1 integration.
Class 3 reach v2 (2026-10-26, analysis/class3/gen_reach2.py, misses from miss_dump.py): the metric canonicalises
tautomers, gen_reach.py did not; 5/88 class-3 truths are only a tautomer of a training structure (bench artifact).
Tautomer-aware reach: old rules + chain CH2 34% (30/88); + new rules (chain-end homologs +-k CH2 k 1..16 in one step,
aromatic F/Br, SH<->OH, COOH<->CONH2) 49% (43/88). Products per parent still small (median 2, p90 25). Rest: ring
edits, mid-chain double-bond moves, scaffold swaps. Next: realistic spectral analogs, ranking, engine-1 integration.

LB 2026-10-26 (ditygr): p464-gl125 v2 (+ cleanup cell) = 0.470 -> ditygr best 0.461 -> 0.470 (same as the earlier run).
04:25 ditygr submission (no description) = 0.458 (user to confirm it was p464-gl125-pop05, popularity x0.5).
Confirmed via the API: 57616702 = ditygr/casmi26-p464-gl125-pop05 -> popularity x0.5 = 0.458 (vs 0.470). Pushed p464-gl125-pop15 (x1.5).

LB 2026-10-26 (ditygr): p464-gl125-pop15 (popularity x1.5) = 0.460. Popularity scale: x0.5 .458 | x1.0 .470 | x1.5 .460
-> x1.0 is the peak; keep it. Popularity line closed.

Public 0.472 (romantamrazov/casmi-2026-spectral-parallax, pulled to ref_notebooks/parallax, modules in src/): frozen public
0.465 pipeline (same dmitriigluzdov family as p464) -> + sanpier/casmi-spectrum-model-v1 neural RRF on the final lists
(V1 0.25 everywhere 0.466; V2 rank 1 at 0.25, ranks 2-25 at 0.5 = 0.468) -> + MetFrag-lite "physical" overlay +
"evidence-anchored recovery" tail = 0.472. The neural model was trained on all of train.parquet (bench is leaky; LB only).
make_p464.py --neural W_TOP:W_MID adds the V2 step as a last cell (before cleanup); log line "P464 NEURAL done",
failure "P464 NEURAL FAILED" (list unchanged). Built kaggle/p464-gl125-nn (0.25:0.5); local smoke test on 5 test
molecules OK (rank 1 kept, ranks 2+ re-ordered). Not pushed.

Class 3 reach with REALISTIC analogs (2026-10-27). DreaMS/MassSpecGym neighbours (gen_reach_dreams.py): reach@10 12% only,
because MassSpecGym (29k structures) holds the oracle parent for 17/88 (there: 41%). Engine 1's own analog search over
train.parquet, truth structure excluded (gen_reach_engine.py, log work/class3/reach_engine.log; oracle parent in the
top 20 for 26/88): old rules 6 parents 36% | 20 parents 48%; new rules 6 parents 40% | 20 parents 50% (products per
molecule median 14, p90 71 at cap 60; cap 300 adds nothing). Parent count 6 -> 20 is the big lever (+10 points);
new rules +2-4. Reach is not rank: generated products must still win the ranking.

LB 2026-10-27 (ditygr): p464-gl125-nn (p464-gl125 + sanpier neural RRF 0.25/0.5) = 0.473 -> NEW BEST (0.470 -> 0.473;
+0.003, same size as the public 0.465 -> 0.468, within LB noise). Commit run: 12/12 scored on cuda, 1 top-1 change.
Built kaggle/p464-gl125-nn-g20 (+ GEN_N_ANALOG 20) and kaggle/p464-gl125-g20; not pushed.

