NO-GO

**Defaults rejected.** (a) A bigger or new scorer — fits any competition, and it needs GPU that a 9 h session barely fits the incumbent into. (b) External data or pseudo-labels — every published checkpoint used `train.parquet` only (2,440,569 spectra / 275,810 molecules; the 715k pool is decoys-only), so it breaks the protocol and cannot be scored offline. (c) V11's "exclude Tanimoto==1.0 negatives" TODO — replaying the exact sampler over 91,276 real picks found 630 (0.69%) 2D-identical, touching 1.54% of slates. Nothing there.

**How the five were trained** (their scripts + `checkpoint_configs.json`, competition data only):

| member | params | best ep / refit ep | per epoch | training negatives |
|---|---|---|---|---|
| V7-G XInst | 8.34M | 21 / 24 | 650 × bs128 | 16 same-formula mined |
| V7 CrossPhys | 0.65M head | 12 / 14 | k_cands 8 | 8, top-16 mined |
| V9 FwdFrag | 11.52M | 18 / 20 | 104k × bs128 | none |
| V10 FwdFrag | 21.30M | 20 / 22 | 104k × bs192 | none |
| V11 IsomerCross | 12.34M | 18 / 18 | 72k anchors × bs24 | 5 (K=6) |

**Same-formula hard negatives: three of five.** V7-G, V7-CrossPhys and V11 only. V9/V10 are supervised forward-fragment predictors — one structure per sample, `tgt_phys` matched at 15 ppm, no negative ever; their 25-way cache is eval-only. V11's five are mostly isomers (60% top-Tanimoto inside the formula group, `top_k=max(4n,16)`, 40% random same-formula) but not strictly: 0.69% are the identical structure, and shortfalls fill from ±40 nearest mass **regardless of formula**.

**One change.** `--k_slate 6 → 25`, i.e. 24 negatives per anchor. `forward_slates` scores candidates independently, so K never enters inference; it only widens the InfoNCE denominator to the deployed width.

**Tiny run** (their script, 1 epoch, CPU bs8, seed 20261203 = identical init across arms, 99×25 bench, truth at slot 0):

| | K=6, 30 steps | K=25, 30 steps | K=6, compute-matched |
|---|---|---|---|
| MRR@25 | 0.4980 | 0.6465 | 0.6359 |
| jitter bar (fit-selected, md5 test half) | 0.4931 | 0.6305 | 0.6230 |
| arm − bar | −0.0003 | −0.0013 | +0.0136 |
| train s | 86.6 | 420.3 | 363.4 |

Same init, 30 steps each, K=25 leads by **+0.1485** (95% CI [+0.089, +0.210], rank-1 46/14) — but it burns 4.85× the step time. Given the same ~370 s, K=6 reaches 0.6359 and the gap collapses to **+0.0106**, CI [−0.065, +0.045]. The flag is compute, not signal. Independent same-config runs spread 0.547–0.618, so only paired deltas mean anything here.

**Cost.** Measured twice: 4.85× in the runs, 5.03× interleaved in one process (10.53 vs 2.09 s/step; exponent 1.13 over the 4.17× candidate count). One stage is 18 epochs × 72k anchors and must finish inside one 9 h notebook — the script has no resume, its only `load_state_dict` is a post-run integrity check — so K=25 needs 5× a stage that already fills the cap: ~45 h, over Kaggle's 30 h/week for one stage, and CV+refit doubles it.

**Verdict.** NO-GO. +0.0106 ± 0.055 at matched compute, paid for with 5× the GPU and a stage that no longer fits one session, is not a trade to make in six days with no second attempt. A better V11 is also a replacement, not a seventh member: its whole marginal contribution is +0.0023 (`ens910` 0.83266 → `ens91011` 0.83494 at w=0.08; standalone 0.7502, corr 0.766/0.794 to V10/V9), so even a real +0.02 standalone lift moves the fusion ≈ +0.0004.
