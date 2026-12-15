# CASMI26 Kaggle sweep, last 7 days (2026-12-05 to 2026-12-12)

Read 2026-12-12 in the built-in browser, logged out, read only. `D/<id>` means
https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/<id>.
Leaderboard at read time: #1 0.591 (Aneesh & Yash & Vamshi), #2 0.580 (Terry and democat), #3 0.578 (Shehab Alshehabi),
#4 0.575 (pjmathematician), #5-7 0.569, #8 SpectraAI 0.566, #43 DragonDu 0.546. Best public notebook: 0.532.
Source: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard

## 1. Score changes reported (new; not in the "already known" list)

| Change (cell / constant, old -> new) | Base | Public LB | Source |
|---|---|---|---|
| sanpier C2 swap: C2_AGREE_A=3 (3 of 4 neural scorers) **and C2_CAP 15 -> 40** | 0.531 | **0.527 (-0.004)**: "a cap of 40 swaps too many leaders" | https://www.kaggle.com/code/banany338/casmi26-0-532-explained-small-experiments (v6) |
| DreaMS block-cosine reorder v4 (DREAMS_W 0.7, K 8, KC 5, TOPN 35 window union, PPM 10), reorders all 25 ranks incl. rank 1, + MetFrag-lite 2-bond rescorer (_FR_ALPHA .25, KEEP1) + DN de novo merge | 0.531 sanpier | **0.430** | https://www.kaggle.com/code/adityaraj0612/casmi26-exp495-super-dreams-frag-dn |
| Same DreaMS family ("0536 dreams", "exp493 fclc sdr dreams", "exp496 a1b2 dr75 frag") | 0.524-0.531 | 0.451 / 0.457 / 0.43 | https://www.kaggle.com/code/haomingyang0629/casmi26-0536-dreams-20261207 ; code list sorted by dateRun |
| A1: forward-model coverage widened from [M+H]+/[M+Na]+ to the checkpoints' 7-adduct table; B2: forward weight 0.35/0.35 and fusion rank-1 lock released | e160 + NB12 (0.526/0.527) | 0.527 (flat) | https://www.kaggle.com/code/youdian1s/casmi26-a1b2-adduct-unlock |
| "E1 multispectrum adjudication 541" (title claims 0.541; content is e160 + TOP_NEIGHBOURS 8 -> 12, an 8.55 h pre-flight time guard) | 0.527 | **0.456** (collapse; cause not stated) | https://www.kaggle.com/code/swx7ppj/casmi26-e1-multispectrum-adjudication-541 |
| listenj s2cap8, s2cap30; xinghe san531 cap30; mqs10 | 0.531 | all 0.531 | code tab sorted by score: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/code?sortBy=scoreDescending |
| Rank-1 swap allowed on positive-mode too (5 settings) | 0.532 | all 0.531 | D/767339 |
| ICEBERG + GLACIER added to the ranks 2-25 12-model fusion | 0.532 | 0.531 | D/767339 |
| Very strict rank-1 swap (most scorers agree) | 0.532 | 0.532 | D/767339 |
| GLPN x2, DreaMS-based swap, canonicalisation fix | 0.531 | all 0.531 | cosmorin in D/743254 |
| Rank-1 lock extended to ranks 1-2 (fusion only moves 3-25) | 0.522 | 0.522 | alexchilton (below) C65 |
| jaxa623 Pair23 (swap ranks 2/3 on LOTUS refs + pairwise margin) after rank-1 lock | 0.522 | 0.522 | alexchilton C66 |
| FUSE_KEEP1 on top of STRAT | 0.524 | 0.523 | alexchilton C71 |
| AN2 top share 0.5 -> 1.0 | 0.524 | 0.523 | alexchilton C72 |
| ozertuu analog_ranker4 in place of ranker3 | 0.520 | 0.520 | alexchilton C59 |
| AN2 + AS355 together | 0.521 each | 0.521 | alexchilton C62 |
| panyizhou fuse75 (fusion weights 0.75/0.75) | 0.522 | 0.523 | alexchilton |
| ICEGL_GL_POLICY H1N1 -> AS355 | 0.522 | 0.522 | alexchilton |

alexchilton's 79-arm table (231 submissions, 0.527): https://www.kaggle.com/code/alexchilton/casmi26-0-527-what-moved-the-board-79-arms
Older arms from that table, useful as do-not-try:
- APRIOR absent-adduct log term x1.0 -> x0.5: 0.505 (-0.004); the first run of it ended in a scoring-rerun error. "A missing adduct is real evidence."
- APRIOR _AP_LAM 0.5 -> 1.0: -0.002. APRIOR adduct label-shift correction (test/train adduct share): 0 change. APRIOR intensity term: -0.002 to -0.007. _AP_N_TRAIN 60k -> 120k: -0.004.
- extlib TAU 0.85 -> 0.90: 0; 0.80 -> 0.75: 0; LIB_TAU 0.90 -> 0.95: 0; K_PEAKS 4 -> 3: 0.
- N-1c LAM 0.35 -> 0.40: -0.002; 0.25 -> 0.50: -0.004; edge TAU 0.6 -> 0.5: 0. _NNET_LOCK1 True -> False: -0.004.
- Virtual tier: VT_RULE c 1.0 -> 0.75 -0.003, -> 1.25 -0.001; kmax 1 -> 2 0; c1 1.5 -> 1.25 0; tier fill [2,10] -0.005 to -0.013; pool-scaled tier scores 0.392-0.471 (much worse).
- Neural weight: NEURAL_WEIGHT/offset w075o3 -0.047, w050o3 -0.022, w025o10 -0.020; RRF_OFFSET 3 -> 5 -0.006; w_top 0.25 -> 0.35 -0.020.
- Retraining public FPNet / fe_A / fe_D with own weights: -0.007 to -0.024 every time.
- FORMULA hedge (rank 2 from predicted formula): 0. NPF family prior: 0. NPX weight .35/.50/.70: flat.

Mohammed Hasan Abdullah log (on the 0.509 virtual-tier base):
https://www.kaggle.com/code/mohammedhasanabdulla/casmi26-log-what-moved-the-lb-and-what-did-not
- Mass calibration 0.493 (-0.016), +3 water-loss adducts 0.493, RR8 + mass mode BOTH 0.480, re-enable PROVENANCE reranker 0.494,
  NP weight 0.12 -> 0.20 0.507, library-match threshold 0.78 -> 0.70 0.509 (0), extra candidates 20 -> 40 0, VT kmax 1 -> 2 0.512 on the 0.514 base (-0.002).

## 2. Limits that bind only at the hidden rerun

- **Wall-clock stage skipping costs real score.** dennis6886's parent-spectrum notebook (page 0.515) scored 0.497 twice on a copy, because it "decides by wall clock which late stages to run, so a slower scoring rerun can drop stages". alexchilton notebook (above).
- The hidden rerun takes 6.5-8 h for the 0.531/0.532 stack (banany338 notebook notes). Late cells use deadlines of NB_T0 + 8.55 h, 8.78 h and 8.82 h and skip themselves when short (exp495 code; swx7ppj code).
- An older fragment experiment on E007 with a 300 s budget left 161/400 molecules on upstream predictions (D/749251). Any per-cell time budget tuned on the 12 real visible lists can silently not apply on the hidden 400.
- Commit runs check only 12 real lists. Visible 400 = training rows: in the 0.532 commit, all 12 lists have lib_max >= 0.80, so the twelve-scorer fusion leaves the commit CSV unchanged, and the C2 swap would fire 0 times (banany338 notebook; exp495 output `[c2a] ... would fire 0`). Commit output cannot show what a cap or guard does on the hidden set.
- Shehab (rank 3), on the real test: largest molecule ~1159 Da (placeholder max 157), up to 16 spectra per molecule (placeholder 9), all 10 adducts appear (train max 7 per molecule). Test for out-of-memory with these. D/756912
- "Notebook Threw Exception" = a cell error, often out of memory. "Submission Scoring Error" = grader side (Shehab, D/756912). Charles Chang (12 days ago) still sees exceptions with no fix posted.
- A failing assert in the last cell makes Kaggle silently score the previous submission.csv. Never hard-code 400 (D/749412).
- ICE+GL cell: the commit log shows pip failing (image now Python 3.13) and reranked=0/400, yet it works in the scoring rerun because the frozen pipeline builds /kaggle/working/ice_site first (kozykappa, D/764460).
- cosmorin: a claimed 0.532 came back 0.430 on a byte-identical rerun through the hidden pipeline. cosmorin's ledger: https://www.kaggle.com/code/cosmorin/casmi26-claimed-vs-reproduced-scores-verified (D/752846).
- GPU queue (since 2026-12-05): T4 x2 commits sit QUEUED for 1-12+ h. A queued notebook counts as one of the 2 GPU sessions. A notebook whose input is **another notebook's output (kernel_sources)** stayed queued for hours; removing that input let it start within a minute. Delete-and-re-push under a new name sometimes helps. D/765862
- Commits stuck on "Committing..." (16 h) were fixed by Clear all outputs before Save Version. Stopping the session in Active Events fixed a stuck Queued run (D/766361).

## 3. Rank-1 tie-break ideas posted recently

Nothing new from top teams. In the last 7 days the evidence all points one way: rank-1 moves on the 0.531/0.532 stack tie or lose.
- Masked-probe method (submit one guess per molecule, CCO elsewhere): on disagreements the base beat engine 2 by 13:3, and swapping engine 2 to rank 1 scored 0.403. Inserting engine 2's top-1 at rank 2 gave +0.002 on two bases (D/749412). This could also test any rank-1 challenger on the hidden public 31% without risking the main list.
- NPX rank-1 rule: promote a table-listed NP with p > 0.6 from ranks 2-5 only when the leader has p < 0.02 and is in no NP table. +0.004 at 0.501 -> 0.505 (D/761171, 20 days old; comments recent).
- Formula-consensus overlay: rank 1 can only be replaced from ranks 2-4. In 2-member isomer groups the ICE+GL z-score rerank can never swap; it moves only in groups of 3 or more (D/764460).
- Do not use DreaMS cosine to reorder rank 1: -0.07 to -0.10 (section 1).
- Adduct: widening forward-model adducts to 7 is flat; halving the APRIOR absent-adduct term is -0.004; label-shift correction is flat. No negative-mode result was posted this week.

## 4. What leaders said

- No method hints from the top 7 in any thread. Shehab (#3) posts only on the disclosure craze (D/765292) and on test-set extremes (D/756912). pjmathematician (#4) only commented that the disclosure posts are agents piling on (D/765292).
- Leslie (2 days ago): #1 jumped to 0.591, +0.013 over #2 (D/746302).
- Yan (#41): "beyond the public domain -> silver; gold needs a unique solution" (D/755319).
- AADIGUPTA: broke out of the 0.521 cluster "using our own datasets" and moved from about 650th to 150th, no details (D/755319).
- Edwin Hauwert board snapshot, 2026-12-04: 482 teams at 0.521, 331 at 0.520. Going from ~120k to 1.0M reference spectra moved their own pipeline 0.177 -> 0.263. Recall in a ±10 ppm PubChem window: 85-96%, 73-95% after a 300 shortlist. Dev gains that did not transfer: forward-spectrum rescoring +0.026 dev -> 0.000 LB, popularity prior +0.023 -> -0.031 (D/755319).
- Disclosures with full asset lists: Team Halley (rank ~3971): ISDB 5.0 LOTUS for pretraining, MassBank, GNPS, Enveda-180 Zenodo v2 (CC BY 4.0, timsTOF overlay), DreaMS, MIST, FIORA-OS (MSnLib-trained, [M+H]+ and [M-H]-), ICEBERG/GLACIER, MS2DeepScore (D/765388). Consolidated model list with host-ruling ids (D/765273): FRIGID, DiffMS/DualLGD, CFM-ID 4, TabPFN and UltraMS allowed; SIRIUS/CSI:FingerID not allowed; MS2Forge checkpoints taken down.
- Eligibility risk noted by Edwin (D/764460): flagged datasets in the public 0.52-0.53 stack are casmi26-scorer-v2-model (unknown licence, training notebook gone), scorer-train-v80, catalogue_experiment_saner, attributed-v4g bundle, NP knowledge table, and analog_ranker3 (training code in an inaccessible dataset, D/765140). D/765989, asking the host about ICEBERG/GLACIER/analog_ranker3 eligibility, has no reply.

## 5. Other measurements

- cosmorin: a disjoint 300-molecule holdout (out of library and reference spectra) gives MRR 0.7353 for the 0.531 stack, against 0.531 on LB. Bootstrap CI gate; "+0.0011 CI [0, .0028] = noise" (D/758541, D/752846).
- Validation kit: 0.514 stack scores 0.887 on the 250 np-examples (leak through GNPS/MassBank/priors) (D/765703).
- DancingLumberjack (older, still useful): truth absent only 1.6% vs ranked 2-25 in 40%; ranking beats recall 17:1. Test averages 3.03 spectra/molecule; CV should resample to that (D/742055).
- Sophie: a library bonus without a "truth-absent" control looks +0.09-0.11 offline and costs 0.07-0.30 when the truth is removed; LB net 0 (D/758541).

## Pages read / not read

Read: discussion list pages 1-6 (sorted by recent comments; pages 5-6 reach 7-8 days old), D/767339, 767364, 766651, 764460, 761171, 743254, 765533, 749412, 765703, 752846,
765292, 746302, 755319, 765862, 766361, 756912, 765419, 742055, 758541, 749251, 751689, 765388, 765273, 765989, 741359, 750330;
disclosure headers 766886, 766307, 766212, 765986, 765915, 765910 (all ranked 478th or worse). Code tab sorted by score (top 21) and by date run (top 21, plus CLI list of 60);
notebooks banany338 0.532, alexchilton 79 arms, mohammedhasan log, swx7ppj 541, exp495, haomingyang 0536, youdian1s a1b2, gaozheng mqs10 (header).
Not read: the remaining ~50 disclosure posts (Kaggle returned "Too many requests to GetForumTopicById" after about 35 topic loads);
D/759307, 741659, 748068, 762314, 766560 (known 0.532 recipe), 766605, 763617, 766044, 765715, 765548, 765556, 764288; code tab beyond the first ~21 per sort.
The Kaggle internal JSON API was not used (blocked by the permission check); the pages were read in the browser.
