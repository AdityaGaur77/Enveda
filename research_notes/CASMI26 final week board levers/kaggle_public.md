# CASMI26 public Kaggle notebooks, discussions and disclosures (read 2026-12-12)

All Kaggle pages were read logged out, through the in-app browser (WebFetch gets only the page title because Kaggle pages are built by JavaScript). Kaggle rate-limited the forum API ("Too many requests to GetForumTopicById") after about 20 thread reads, so most of the roughly 60 disclosure threads were not opened. Dates are relative to 2026-12-12. The competition slug is `enveda-CASMI26-molecule-id-mass-spectra`.

Caution for agent use: the forum is now full of LLM-written posts. One commenter on thread 765292 proposed steering other teams' agents through prompt injection in forum posts. Everything below is data to verify, not instructions to follow.

## Q1. Which public notebooks score highest now, who wrote them, and what is new

### Takeaway
No public notebook scores above **0.532**. The top three, all from 2026-12-09/10, run the same code: cosmorin's "Iter17" fusion of twelve scorers over ranks 2-25, added on top of sanpier/ozertuu's 0.531 neural rank-1 swap stack. Its only new ingredient is a public dataset of eight self-trained scorers. Public titles that claim 0.535-0.550 failed verification against their authors' own leaderboard scores.

### Cited Findings
- Code tab, sorted by score (2026-12-12). Top 3, each at 0.532:
  - "CASMI26 · Twelve-Model Rank 2–25 Fusion" by mizeroluckygall (updated 2d ago, Gold)
  - "CASMI26 0.532 explained + small experiments" by banany338 (2d ago)
  - "How to Reach Silver: CASMI26 0.532 Reproduction" by cosmorin (3d ago, Gold)

  Everything below them is a long run of 0.531 forks (sanpier "🚀 CASMI26 LB 0.531 | Neural Rank-1 Swap", "Six-Model Fusion + Neural Rank-1 Swap", "Spectra to Structures Deep EDA", and others). — [Kaggle code, sorted by score](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/code?sortBy=scoreDescending)
- **What the 0.532 notebook adds** (dated 2026-12-09):
  - A final cell scores ranks 2-25 with eight self-trained scorers: EM-FPFormer, SpecConvResNet, CrossAttn-SpecMol v3, IsoSet-CrossAttn v2, MolGraph-2D v2, AtomPeak-Bridge v1, FragDiff-EMFormer v2 and FragDiff-Bridge v1. Together they carry 55% of the weight.
  - The cached jnliang V10/V9/CrossPhys/V11 forward-fragmentation scores carry the other 45%.
  - Scores are combined as 0.75·z-score + 0.25·RRF (k=4), then blended with the current position (−log(1+i) + 0.31·sig).
  - Rank 1 is locked, lists with lib ≥ 0.80 are skipped, and the cell fails closed (any error keeps the previous file).
  - The scorers are in the public dataset "casmi26-neon-3neural-scorers" (CASMI26 Neon 3 Self-Trained Neural Scorers).
  - Sources: [mizeroluckygall notebook](https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion); [cosmorin thread 766558](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766558)
- **Full stage list of the 0.532 notebook**, a useful checklist of public levers (2026-12-09). In order:
  1. Base pipeline, with a 50/50 z-score ensemble of the public v1 and v80 spectrum models.
  2. Fragment check.
  3. timsTOF mass-accuracy prior on ranks 2-25.
  4. N-1c test-set molecular networking, D-L1 training-library anchors with edit-mass plausibility, and a dual-mode mass check for molecules seen in both ion modes.
  5. GNPS/MassBank rank-1 promotion with a rank-2 hedge.
  6. Tail rescue, plus a learned fragment reranker on ranks 3-25 (FR3to25).
  7. APRIOR/UNIQ/NPX/NPF/E180X structure priors.
  8. V66AG analog channel with TOP_NEIGHBOURS=12.
  9. Virtual NP tier with a VT×analog agreement bonus.
  10. Formula-consensus overlay and AN2 rank-2 insert.
  11. Six-model isomer fusion: ICEBERG 0.25, GLACIER 0.25, V10 0.22, V9 0.10, CrossPhys 0.10, V11 0.08. It uses "H1N1" inputs: real [M+H]+ spectra, or [M+NH4]+ / [M−H2O+H]+ spectra relabelled as [M+H]+ for ICEBERG/GLACIER.
  12. STRAT weak-group revert.
  13. Neural rank-1 swap: at most 15 molecules, all four scorers must agree, lib ≥ 0.825 is skipped.
  14. Twelve-model fusion over ranks 2-25.

  Source: [mizeroluckygall notebook](https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion)
- **Lineage of public scores** (cosmorin ledger, December 2026): alexchilton/ozertuu 0.467 → 0.487 → 0.492 → 0.495 → 0.511 → 0.524 → 0.531. Each step reproduced "to the third decimal". The steps were jnliang e160 0.526, yunlong's neighbour count 8→12 (+0.001), and ozertuu's neural rank-1 swap on ICE-blind lists (+0.004 → 0.531). — [cosmorin ledger](https://www.kaggle.com/code/cosmorin/casmi26-claimed-vs-reproduced-scores-verified); [thread 766558](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766558)
- **Claims that failed verification** (cosmorin ledger):
  - Titles claiming 0.535/0.550 ("kz535", "kz550apex" by guiwuer) and 0.541 (swx7ppj): each author's own team score in the leaderboard CSV is 0.531.
  - adityaraj0612 "exp495 Super-DreaMS" claimed 0.532. A byte-identical rerun scored **0.430**. The ledger blames DreaMS-embedding candidate channels that are not stable across reruns.

  Source: [cosmorin ledger](https://www.kaggle.com/code/cosmorin/casmi26-claimed-vs-reproduced-scores-verified)
- **Two mechanisms scored above 0.531 by their authors**, tested offline on a 300-molecule holdout (base MRR 0.7353):
  - hewulayu "MASS-TOP8 final-stage mass-band reorder" (author LB 0.539): +0.0011, 95% CI [0.0000, +0.0028].
  - abhishekgodara "published-example exclusion" (author LB 0.535): +0.0000 when applied to ranks 2-25 only, and +0.0033, CI [0, +0.0083], when it may move rank 1.

  Source: [cosmorin ledger](https://www.kaggle.com/code/cosmorin/casmi26-claimed-vs-reproduced-scores-verified)
- **abhishekgodara's own last-stage steps** (disclosure 765296, 2026-12-05; rank 278): "in-test structure propagation, the source-genus consensus over LOTUS, published-example exclusion". These use a fingerprint network, contrastive spectrum-structure scorers and LightGBM rankers trained on train.parquet. Candidate tables are prvsiyan/coconut-casmi26-candidates and xjoannax88/casmi-pubchemlite-candidates. — [thread 765296](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765296)
- **Variants that changed nothing on the 0.531 base:**
  - banany338: rank-1 swap cap 15→20, library guard 0.825→0.70, and 3-of-4 scorer agreement all stayed at 0.531. Cap 40 with 3-of-4 dropped to **0.527**. — [banany338 notebook](https://www.kaggle.com/code/banany338/casmi26-0-532-explained-small-experiments)
  - cosmorin: eight variants (GLACIER PosNeg swap layers, a DreaMS-GINE arm, swap cap and agreement variants) all scored exactly 0.531. — [cosmorin ledger](https://www.kaggle.com/code/cosmorin/casmi26-claimed-vs-reproduced-scores-verified)
  - Sumeet Kumar (2026-12-12): swap on positive mode with five settings gave 0.531; ICEBERG+GLACIER added to the 2-25 fusion gave 0.531; a strict swap gave 0.532. — [thread 767339](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/767339)
- **imissher** (2026-12-10, rank 478): "rank-1 unlock in the same-formula fusion, and removal of the AN2 rank-2 insert". No score was given. — [thread 766886](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766886)
- **pixelrahulnotfound** (GitHub, undated): guiwuer "DreaMS union fork" targets about 0.532. It uses 1024-d DreaMS embeddings and a block-cosine reorder fused with the chain order by RRF. This is the same DreaMS family the ledger flags as unstable on rerun. — [GitHub](https://github.com/pixelrahulnotfound/enveda-CASMI-2026)

### Inferences
- The public frontier is 0.532, against 0.591 for the leader. All public-to-gold progress since the 0.531 block is worth about one molecule. Teams above 0.55 are not using anything shown in public notebooks.
- The only public 2-25 lever with a verified LB gain beyond what the team already has is cosmorin's eight-scorer fusion dataset (+0.001). MASS-TOP8 (hewulayu) is a weak positive on holdout. Genus consensus over LOTUS and in-test structure propagation are named but not described.

### Gaps
- The mechanics of hewulayu's MASS-TOP8 and the 0.539 notebook itself were not found. It may be private or rate-limited.
- There is no public write-up from any top-30 team.

## Q2. What discussion posts say top teams do

### Takeaway
Top teams have published almost nothing about method. Their only disclosures are of external data.
- **SpectraAI** (now 8th, 0.566, 39 entries): pretrains its own *forward MS/MS fragmentation model* on MassSpecGym, then fine-tunes it on train.parquet.
- **DragonDu** (43rd, 0.546): adds ISDB-LOTUS in-silico spectra (CFM-ID 4) as an extra candidate source.
- **Shipei Xing** (63rd): adds msbuddy formula annotation, FIORA-OS and other models.

### Cited Findings
- **Leaderboard on 2026-12-12**, top 10 by public score (entry counts in brackets):
  1. Aneesh & Yash & Vamshi 0.591 (186)
  2. Terry and democat 0.580 (368)
  3. Shehab Alshehabi 0.578 (399)
  4. pjmathematician 0.575 (430)
  5. tu tu tu du 0.569
  6. Ignis in Specu 0.569
  7. 24/365 0.569
  8. SpectraAI 0.566 (39)
  9. trust CV !! 0.562
  10. Oikantik Basu 0.561 (95)

  Further down: 15 Allen 0.558; 34 Vladimir Iglovikov 0.549 (28 entries); 43 DragonDu 0.546; about 49th place = 0.545. — [Kaggle leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard)
- **SpectraAI** (posted 2026-12-06, author "CZH Peter", 8th): uses "MassSpecGym public academic MS/MS dataset ... used for pretraining our forward MS/MS fragmentation model prior to fine-tuning on the official CASMI 2026 train.parquet". It also uses the standard public stack: V66AG, omerfarukmerey 0.524, v80, sanpier v1, fold-safe FPNet, FR3to25, bgunshui v2, x1full, the vt0/vtlp/vtpid VT tables, MassBank-harmonized, GNPS-full, and the dmitriigluzdov NP and popularity tables. It does **not** list ICEBERG/GLACIER or jnliang scorers. — [thread 765430](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765430)
- **DragonDu** (2026-12-07, 42nd at the time):
  - Builds on four public notebooks: adityaraj0612 exp355 0.511 icegl-only, omerfarukmerey 0.524, kozykappa "0.527 6-scorer fusion analog n12", and sanpier 0.531.
  - Adds "ISDB-LOTUS in-silico spectra v5.0.0 (Zenodo 14887271, CC BY 4.0; CFM-ID 4 predictions for LOTUS structures), used as an extra candidate source", plus "small re-ranking models of my own" trained on train.parquet.

  Source: [thread 765672](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765672)
- **Shipei Xing** (2026-12-07, 63rd):
  - Tools: msbuddy v2.1.2 (MS/MS molecular-formula annotation, public zero-NIST weights), DreaMS, FIORA-OS v1.0.0 (dual-polarity forward model).
  - Kaggle assets: kingdamon/casmi26-wsp-spectrum-embedder (Kaggle Model), ahmedberatozer/casmi26-fiora-os-v1, sid0sid/casmi26-v15-assets (dreams_np_best.pt, spec2fp_v3_best.pt), aryanawasthiteykik/casmi26-gnps-community-cc0, aideesis/casmi26-dn-model-v1.
  - Spine: dennis6886/casmi26-candidate-rank-stability.
  - Mentions possible "de novo / analog / reranking models" of their own.

  Source: [thread 765655](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765655)
- **Top-5 posters in the meta thread** (Shehab Alshehabi, 3rd; pjmathematician, 4th) gave no method hints. They called the disclosure-post wave LLM-agent-driven. — [thread 765292](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765292)
- **Shake-up worry** (2026-12-12, sghwr): public notebooks "heavily rely on PubChem popularity / literature priors and heavily tuned post-processing", and clean offline CV gains did not transfer to the public 31%. — [thread 767364](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/767364)
- **Earlier validation threads, by title only:**
  - "Identity-disjoint CV: 0.75 becomes 0.109, and 45% of your public gains are noise" (suyuchuan, about 2026-11-28, 762779)
  - "Our ranker gained +0.12 on validation and lost on the LB: the validation sets leaked each query's class" (764763)
  - "Random splits leaked badly … 47% overlap" (764804)
  - "Your CV is lying to you: MRR 0.887 locally vs 0.514 on the LB" (765703)

  Source: [discussion list p.2/p.5](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion?sort=published&page=5)

### Inferences
- SpectraAI reached 0.566 with 39 entries, without the jnliang/ICEBERG fusion stack. Its edge is most likely the domain-adapted **forward** model (MassSpecGym pretraining, then fine-tuning on train.parquet, which includes Enveda-180 timsTOF spectra) used as an isomer scorer. That is a different lever from fine-tuning a spectrum→structure scorer on timsTOF.
- Teams 1-7 (0.569-0.591) have disclosed nothing found here; their posts may sit on pages the rate limit blocked. Treat their methods as unknown.

### Gaps
- Disclosure posts from teams ranked 1, 2, 4-7 and 9-30 were not found. About 40 disclosure threads on pages 2-5 went unread (rate limit). The thread titles that look like strong teams are CHU1PC 765678, holeon 765575, Marlubie 765432, 扣一送地狱火 765446, Idasi 765431, nagabhanuja "PhysSpec-Apex" 765585 and Kemal Çoban 765366. Their ranks are unknown.

## Q3. Posts on candidate generation, formula determination, timsTOF tricks, ensembling, test-time rank tricks

### Takeaway
New concrete items for this team:
- msbuddy formula annotation
- the external Enveda-180 Zenodo release (same timsTOF instrument, about 3.7k structures not in train)
- TIMS-Bench and the GNPS timsTOF/REFRAME libraries
- FIORA-OS for negative mode
- MIST (MassSpecGym checkpoint)
- in-test structure propagation
- LOTUS genus consensus
- "published-example exclusion"
- MASS-TOP8 mass-band reorder
- a z-score + RRF rank blend that moves the list only gently

### Cited Findings
- **Formula determination.** msbuddy v2.1.2 is used by Shipei Xing (63rd). — [thread 765655](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765655). The 0.532 stack's own formula step is a "formula-consensus overlay" (shalukumari456 exp375). — [mizeroluckygall notebook](https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion)
- **Same instrument as the test set (timsTOF data):**
  - The external Enveda-180 Zenodo release (DOI 10.5281/zenodo.20436851, v2 21346580, CC BY 4.0) has "~3,719 out-of-train structures / ~14.5k spectra" plus CCS and retention-time columns. train.parquet already holds 1,153,785 Enveda-180 spectra (182,941 compounds). No host answer was visible on 2026-12-12. — [thread 765066](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765066)
  - Team Halley uses it as a "same-instrument Bruker timsTOF Pro 2 reference overlay". — [thread 765388](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765388)
  - Asked about but not answered as of the comment: TIMS-Bench (Zenodo 20816379, CC BY 4.0, which includes a NIST SRM spike-in file), and the GNPS timsTOF ion-mobility and REFRAME libraries. — [host thread 750330 comments](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330)
- **Candidate sources disclosed:**
  - ISDB-LOTUS v5.0.0 in-silico spectra (Zenodo 14887271 or 14515003). Team Halley pretrains its multi-spectrum transformer "SpecMol-v2" on it. — [thread 765388](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765388)
  - Refresh mounts: pri2si17/coconut-natural-products-2026-09, cosmicbe/casmi26-pubchemlite, markbarney/casmi26-massbank-open-202611, sergiomalv/casmi-open-msms-spectra. — [thread 766307](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766307)
  - MSnLib v7 (Zenodo 16984129, the open data FIORA-OS was trained on). — [thread 765388](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765388)
  - PubChemLite for Exposomics (Zenodo 17205446) and the PubChem CID-Mass/InChIKey/SMILES extras. — [thread 750330](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330)
- **Negative mode.** FIORA-OS is "orthogonal forward MS/MS spectral prediction for [M+H]+ and [M-H]- (especially negative-only test molecules)". ICEBERG/GLACIER are positive-only. — [thread 765388](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765388)
- **Ensembling recipe** (0.532): 0.75 z-score + 0.25 RRF (k=4) over 12 scorers, blended with the current position at w=0.31, ranks 2-25 only. — [thread 766558](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766558)
- **Test-time / list tricks named:**
  - in-test structure propagation, LOTUS source-genus consensus, published-example exclusion (abhishekgodara) — [765296](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765296)
  - MASS-TOP8 mass-band reorder (hewulayu) — [cosmorin ledger](https://www.kaggle.com/code/cosmorin/casmi26-claimed-vs-reproduced-scores-verified)
  - "rank-1 unlock in the same-formula fusion" (imissher) — [766886](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766886)
- **Old trick thread** (hengck23, about Oct 2026): "trick: train a smiles to MS/MS predictor too!" (744343), meaning a forward model for reranking. This is the same idea as SpectraAI's. Title only was read. — [discussion list by votes](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion?sort=votes)

### Inferences
- "Published-example exclusion" most likely demotes candidates that are known published test examples (for example, the 250 enveda-np-examples, or the visible test molecules) on the theory that hidden molecules differ. The holdout gain is zero on ranks 2-25. This is unverified and risky.
- The Enveda-180 Zenodo extras (about 3.7k structures on the test instrument, absent from train) are the most direct candidate-pool or library add that the team may not have. Confirm whether it is already covered before spending time on it.

### Gaps
- No post found describes how top teams generate candidates for Class-3 novel molecules, beyond VT, analog and ISDB.
- No host ruling on Enveda-180 Zenodo, TIMS-Bench or REFRAME was found.

## Q4. External datasets and models people attach

### Takeaway
Nearly every disclosure, including SpectraAI's, attaches the same public stack. Less common items, each with its source:

| Item | Source thread |
|---|---|
| cosmorin neon-3neural-scorers | 766558 |
| MIST mist_msg_noaug.ckpt (Zenodo 23303289, allowed 757307) | 765273, 765388 |
| FIORA-OS | 765655, 765388 |
| msbuddy | 765655 |
| UltraMS (Dsadd4/UltraMS, disclosed in 765106) | 765273 |
| FRIGID (coleygroup, MassSpecGym+NPLIB1, CC BY-NC weights, allowed) | 765273 |
| DiffMS / DualLGD | 765273 |
| MS2DeepScore 2.0 | 765273 |
| TabPFN v2 | 765273 |
| kingdamon wsp-spectrum-embedder | 765655 |
| sid0sid v15/v17 Spec2FP / DreaMS-NP / ranker | 765655, 766212 |
| n10705013 DreaMS align assets | 766212 |
| aideesis dn-model-v1 | 765655 |
| ahmedberatozer fpnet/v3/v4b models with public training code | 765273 |

### Cited Findings
- **Standard stack in nearly all disclosures:**
  - samartalwar MassBank-harmonized; taeyangg4 extlib-gnps-full and fr3to25-clean
  - sanpier spectrum-model-v1 and catalogue-experiment-saner
  - dmitriigluzdov: fold-safe-fpnet, NP knowledge table (LOTUS CC0 and NPAtlas), NP panel benchmark, pubchem-popularity-prior, attributed-v4g reproduction assets (including DreaMS fine-tune fe_D.pt)
  - bgunshui scorer-v2, ishankarnick x1full / vt0 / vtlp / vtpid, popwenman v80
  - ahmedberatozer ICEBERG/GLACIER
  - jnliang v7-crossphys / v7-xinst / v9 / v10 / v11
  - metric/rdkit-2026-3-3-wheel

  Sources: [766886](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766886); [766307](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766307); [765430](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765430)
- **Consolidated list of open models and host rulings** (JK, 2026-12-05):
  - Allowed: DreaMS, ICEBERG 2.1 / GLACIER (MassSpecGym weights only), MIST, UltraMS, FRIGID, DiffMS, DualLGD, CFM-ID 4, TabPFN, MS2DeepScore, FIORA-OS, ChemBERTa.
  - Not allowed: SIRIUS/CSI:FingerID (751373), and open LLMs such as Qwen without data provenance (760387).
  - Pending: GLMR, JESTR.
  - Taken down: MS2Forge (2026-11-29).
  - Flagged caveats: V66AG analog_ranker3.txt (training code in an inaccessible dataset, 765140), and bgunshui v2 (license "unknown").

  Source: [thread 765273](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765273)
- **Host ruling** (David Healey, about 2026-10): CC-BY-NC and other non-commercial open data are allowed. NIST and its derivatives, including model weights, are not. — [thread 750330](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330)
- **Fine-tuned GLACIER.** Zhenrui Weng (1424th) fine-tuned GLACIER on train.parquet Enveda-180 timsTOF spectra only. No score was given. — [thread 765986](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765986)
- **Prize-eligibility risk.** Several teams disabled or retrained V66AG analog_ranker3.txt and bgunshui v2 because of provenance doubts (765140, 763617). — [thread 765273](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765273)

### Inferences
- The levers the team has not closed, ranked by evidence:
  1. A MassSpecGym-pretrained forward model fine-tuned on train timsTOF (SpectraAI, 8th). The team fine-tuned a scorer, not ICEBERG/GLACIER or another forward model.
  2. cosmorin's public eight-scorer 2-25 fusion (verified +0.001).
  3. FIORA-OS for negative-mode isomer scoring, since ICEBERG/GLACIER are positive-only.
  4. msbuddy formula ranking.
  5. Enveda-180 Zenodo extras.
  6. MIST fingerprints.
  7. MASS-TOP8 (weak).
- With about 124 public molecules, one molecule is worth about 0.004 at rank 1 and about 0.0013 at rank 3→2 ([cosmorin ledger](https://www.kaggle.com/code/cosmorin/casmi26-claimed-vs-reproduced-scores-verified)). Public-LB anecdotes of ±0.003 are noise.

### Gaps
- No method detail was found for any team ranked 1-7.
- The cosmorin neon dataset's license and training-data provenance were not checked.
- The content of aideesis dn-model-v1 (possibly a de novo model) is unknown.
