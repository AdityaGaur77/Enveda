# CASMI26: what teams above the 0.531 public stack disclose (as of 2026-12-10 ~18 PST)

How this was read. Kaggle pages are JS-rendered; WebFetch returns only the page title. Pages were read with the
repo's scrapling fetcher (`research/scrape/fetch.py`, headless Chromium, read only, no login), from scrapes saved on
12-09/12-10 (`research/scrape/topic_<id>.txt`, `research/scrape/web/1211/d<id>.txt`), a fresh 12-10 18:10 PST
fetch of the discussion list, and the read-only Kaggle CLI (leaderboard, kernel list, dataset list/file list).
Topic URL pattern: `https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/<id>`,
written below as [T<id>](...). Nothing was posted, downloaded or submitted.
Deadline is 2026-12-14 23:59 UTC, so no top-30 team has published a solution write-up yet. All "method" content below
comes from disclosure lists, public notebooks and a handful of forum posts.

## 1. Leaderboard: who is above 0.535, and who has said anything

### Takeaway
The top 5 (0.569-0.591) have posted no method or disclosure. Of the teams above 0.535, the only ones that posted
disclosure lists are SpectraAI (0.558, rank 11), DragonDu (0.546), winwinwin team (0.538), CHU1PC (0.537) and
Rohan Alex Bimal (0.537). None of these lists gives a score gain per component. I found no disclosure post by
Dmitrii Gluzdov (0.542), who publishes the NP/popularity tables most stacks use. The 12-10 18:10 PST forum list
shows no new topic since 12-09 except cosmorin's 0.532 recipe, an AI-agent workflow thread and Edwin's Alphafill.

### Cited Findings
- Public LB top 20 on 2026-12-10 (Kaggle CLI `competitions leaderboard -s`): 1 Aneesh & Yash & Vamshi 0.591;
  2 Shehab Alshehabi 0.578; 3 Terry and democat 0.578; 4 pjmathematician 0.575; 5 Ignis in Specu 0.569;
  6 trust CV !! 0.562; 7 Need luck. 0.561; 8 Oikantik Basu 0.561; 9 Rafi Hai 0.560; 10 trust LB 0.559;
  11 SpectraAI 0.558; 12 Camaro 0.556; 13 snehal 0.554; 14 RangerSnow 0.553; 15 istinetz 0.552;
  16 (Korean university-team name) 0.551; 17 grinders 0.550; 18 Ben van Dugteren 0.550; 19 Roman Katasonov 0.550;
  20 Seonghyun Ban 0.549 — [Leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard)
- Movement in 24 h: Aneesh & Yash & Vamshi went from 0.569 (rank 4, 12-09) to 0.591 (rank 1, 12-10 08:33 UTC);
  Ignis in Specu 0.556 -> 0.569; RangerSnow 0.543 -> 0.553. Shehab was rank 1 at 0.578 on 12-09 — [12-09 scrape
  `research/scrape/web/1209/lb.txt`](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard)
- Ranks 21-49 on 12-09: AndreyKvachov / r2srini / StupidXie 0.548; Virtute, upshift, Seonghyun Ban, Oleksandr
  Parfionov, DragonDu 0.546 (gold line was rank 24 = 0.546); Harveen Singh Chadha, yangxiao1999, lucky 0.545-0.544;
  Murat Kolic, "Gemini IS ALL YOU NEED", Nyassy 0.544; jp_nerdery, RangerSnow, XSKT, MedHeadz, Sergey Bryansky,
  marvelousu, Jake & James Weatherhead 0.543; Dmitrii Gluzdov 0.542; Yermak Petro, Eli`s_blog, RR & MM 0.541 —
  [Leaderboard 12-09](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard)
- 12-10 03Z CSV (7,224 teams): disclosers above 0.531 are SpectraAI 0.558 (#10), DragonDu 0.546 (#27), winwinwin
  team 0.538 (#84), CHU1PC 0.537 (#94), Rohan Alex Bimal 0.537 (#95), Japan OpenData Lab 0.535 (#130); cosmorin,
  Zhenrui.Weng, "chen" (Hemanth Chengi) 0.532 — [LB CSV, `research/r1210/lbraw/`](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard)
- Shehab Alshehabi (rank 2) only posted to ask why "data disclosure" posts exist ("nothing in the rules mentions
  them") and guessed they began as an LLM agent's misread rule copied by other agents; pjmathematician (rank 4)
  agreed ("overly cautious unaware agents posting them") — [T765292](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765292)
- Public notebooks: the best public score is still 0.531-0.532. The score-sorted kernel list on 12-10 is led by
  mizeroluckygall "Twelve-Model Rank 2-25 Fusion" (Public Score 0.532, v6, 46 min on T4x2; = 0.531 swap stack +
  twelve-model ranks 2-25 fusion, i.e. the cosmorin recipe) and cosmorin "How to Reach Silver: 0.532
  Reproduction"; everything else is 0.531 forks — [Code tab](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/code?sortBy=scoreDescending)

### Inferences
- Disclosure posts are a weak signal. The rank-2 and rank-4 teams call them agent-generated, and the top 5 did not
  post any. The teams that did post list nearly the same public assets, so a list cannot explain a 0.02-0.06 gap.
- The jump to 0.591 in one day is a single large change, not tuning noise: one rank-2->1 move is about +0.004 on
  the ~125-molecule public board, so +0.022 is about 5-6 molecules moved to rank 1, or about 20 rescued from
  absent. Unknown which.

### Gaps
- No method text from any top-10 team. Their solutions will likely appear only after 12-14.
- Teams at 0.555-0.591 (trust CV !!, Need luck., Oikantik Basu, Rafi Hai, trust LB, Camaro, snehal, istinetz)
  posted nothing I could find.
- Not read (headless fetch crashed or timed out): haomingyang0629 "CASMI26 0536 dreams 20261207" (title implies
  0.536; public score not seen, UNVERIFIED; an earlier "541"-titled notebook turned out to be a renamed 0.527 copy),
  and the dataset cards of new 12-10/12-11 uploads c0nn1e/casmi26-spectrum-scorer-np4ens ("natural-product-weighted
  spectrum scorer"), raykkretzschmar/casmi26-gen-v12-rrkm ("GenFwdDAG V12 and NeuralRRKM V1"),
  adororay/casmi26-dreamsfp-d3-full, heliosli/casmi26-regio-xl-ckpt — titles only, from the Kaggle CLI
  dataset list ([Kaggle datasets](https://www.kaggle.com/datasets?search=casmi26)).

## 2. Disclosed methods, data and models that go beyond the 0.531 stack (with score where stated)

### Takeaway
Concrete deltas from teams above 0.531: (a) DragonDu 0.546: ISDB-LOTUS in-silico spectra as an extra candidate
source, plus ICEBERG 2.1/GLACIER run offline and own small rerankers trained on train.parquet; (b) SpectraAI 0.558:
an own forward MS/MS fragmentation model, MassSpecGym-pretrained then fine-tuned on train.parquet, plus the
dmitriigluzdov NP/popularity tables; (c) winwinwin 0.538 and CHU1PC 0.537: very long lists (FIORA-OS timsTOF
negative-mode fine-tune, ICEBERG intensity head trained on train, UltraMS, DreaMS probes, MIST, 67M NP-like DB,
Rhea biotransformation rules, MSnLib, TIMS-Bench). No post states a measured gain for any single component.

### Cited Findings
DragonDu (0.546, solo)
- Builds on the public lineage adityaraj0612 exp355 icegl-only, omerfarukmerey 0.524 "rerank only where it helps",
  kozykappa 0.527 6-scorer fusion + analog N12, sanpier 0.531 neural rank-1 swap (with v66ag analog_ranker3 and
  jnliang e160) — [T765672](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765672)
- Added by him: "ICEBERG 2.1 and GLACIER, MassSpecGym checkpoints (coleygroup/ms-pred, MIT), run offline";
  "ISDB-LOTUS in-silico spectra v5.0.0 (Zenodo 14887271, CC BY 4.0; CFM-ID 4 predictions for LOTUS structures),
  used as an extra candidate source"; "Small re-ranking models of my own, trained only on the competition
  train.parquet" — [T765672](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765672)
- Datasets also attached: ahmedberatozer/casmi26-glacier and -iceberg, all five jnliang scorers (v7-crossphys,
  v7-xinst, v9/v10-fwdfrag, v11-isomercross), ishankarnick vt0/vtlp/vtpid (virtual NP tier), dmitriigluzdov NP
  knowledge table / NP panel benchmark / PubChem popularity prior / v4g assets — [T765672](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765672)
- Note: the Zenodo record for ISDB-LOTUS v5 is given as 14887271 by DragonDu; Team Halley gave 14515003, which an
  earlier check in this repo found to be an unrelated record — [T765388](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765388); [repo note `research/r1210/FINDINGS_FOR_MAIN.md`]
- Verified: Zenodo 14887271 = "ISDB: In Silico Spectral Database (of Natural Products)" v5.0.0 (2025-02-19,
  Allard, Bisson, Rutz; CC BY 4.0): ~1 million cfm-predict 4 MS/MS predictions for Wikidata + LOTUS compounds,
  pos/neg, energyAll and energySum files, 48.9 GB total (largest Wikidata energyAll pos 15.9 GB; smallest LOTUS
  negative energySum 724 MB) — [Zenodo 14887271](https://zenodo.org/records/14887271)

SpectraAI (0.558, rank 10-11, 25 entries only on 12-09)
- "MassSpecGym ... used for pretraining our forward MS/MS fragmentation model prior to fine-tuning on the official
  CASMI 2026 train.parquet"; claims strictly NIST-free — [T765430](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765430)
- Other inputs = standard public stack: samartalwar MassBank harmonized, taeyangg4 GNPS extlib + fr3to25,
  dmitriigluzdov NP knowledge table / popularity prior / v4g / NP panel benchmark, sanpier catalogue, omerfarukmerey
  0.524, josepedrosolano v66ag, popwenman v80, sanpier spectrum model, dmitriigluzdov fold-safe fpnet,
  bgunshui scorer v2, ishankarnick x1full/vt0/vtlp/vtpid — [T765430](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765430)
- Notably absent from SpectraAI's list: jnliang V7-V11 scorers, ICEBERG/GLACIER, sanpier 0.531 swap, neon17 —
  [T765430](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765430)

winwinwin team / "扣一送地狱火" (0.538) — two finals: performance slot + "clean-room" slot
- ICEBERG 2.1 gen.pt/inten.pt plus "our competition-train.parquet-only [M+H]+ intensity head
  inten_p3_full15k_best.pt" — [T765446](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765446)
- FIORA-OS v1.0.0 (BAMeScience, MSnLib-only, zero NIST) plus own "[M-H]- fine-tune fiora_timstof_neg_clean_best.pt"
  on train.parquet — negative-mode forward model — [T765446](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765446)
- DreaMS SSL backbone + "OOF probe heads trained strictly on official train.parquet"; MIST msg_noaug; UltraMS
  unsupervised (develuse ultrams head/evidence); FRIGID; DiffMS; DualLGD; CFM-ID 4; MS2DeepScore 2.0; TabPFN v2
  "for ranker/meta-calibration experiments" — [T765446](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765446)
- Catalogs: PubChem, PubChemLite, keithtyser open-pubchem-tier, LOTUS + ISDB 5.0 LOTUS, many COCONUT mirrors,
  ChEBI, LIPID MAPS, NPAtlas, HMDB, EPA DSSTox; spectral: MassBank, MoNA, GNPS, MassSpecGym, FragHub
  (arsen123/casmi26-fraghub-novel-refs), harmonized GNPS+MassSpecGym (Zenodo 20042904) — [T765446](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765446)
- Also attached, one-off assets: heliosli/casmi26-denovo-v3, heliosli/casmi26-rt-np, heliosli/casmi26-joint-ranker,
  heliosli/casmi26-rr-v3, srinath2495/casmi26-timstof-np-model-weights, romantamrazov/casmi-2026-spectral-parallax,
  pablodiegoo/casmi26-forensic-shift-and-difficulty-priors, nikitayagodintsev/casmi26-multiview-retrieval-weights,
  deepernet/casmi26-formula-prior, deepernet/casmi26-e180-nontrain-tab, xiangqizhang/casmi26-r3-gold-assets,
  dennis6886 spectral-neighbour reranking, cherie01 rlite generation code, monarch252001 bio-hybrid-v4 —
  [T765446](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765446)
  (the post says these "may be used across our final-week iterations"; which ones are in the 0.538 run is not stated)

CHU1PC (0.537; lowasitgoes, tadashikato)
- Own FIORA-OS packaging (lowasitgoes/casmi26-fiora-os-pkt, v1.0.0 MSnLib v7 and v0.1.0 MassBank/GNPS);
  DreaMS fine-tuned on permitted data; MIST CANOPUS/NPLIB1 and MSG checkpoints; UltraMS-Search; FRIGID "for Class 3
  generation" (optional) — [T765678](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765678)
- Structure sources beyond the stack: "Rhea Reaction Database (rhea-reaction-smiles, optional enzymatic
  biotransformation rules)"; "67M Natural Product-Like Compound Database (Tay et al., Sci. Data 2023) ... structure
  retrieval/prior catalog"; ChEMBL 35/37; PubChemLite 2026-11-27 — [T765678](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765678)
- Spectral: Enveda-180 Zenodo v2 out-of-train structures with CCS/RT metadata (aryanawasthiteykik/casmi26-e180-not-in-train),
  sergiomalv open MS/MS (MassBank, GNPS2, MultiMS2 Zenodo 17417089), MSnLib v7/v8, "MIT ICEBERG PubChem In-Silico
  Atlas (optional training/distillation)", conditional: TIMS-Bench v1.0.0 (Zenodo 20816379), ISDB-LOTUS v5,
  GNPS timsTOF / REFRAME libraries — [T765678](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765678)
- Own retrained Engine-2 ranker rows (lowasitgoes/casmi26-eng2-tables-c200) — [T765678](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765678)

Rohan Alex Bimal (0.537)
- Public stack + jnliang V7-V11 + "UltraMS (dsadd4/UltraMS-Unsupervised)", "MIST (mist_msg_aug.ckpt)", "FIORA,
  FraGNNet (public Kaggle CASMI 2026 deployments)", develuse/casmi26-own-extclean-primary, keithtyser open PubChem
  tier, coltondowning NP structure library — [T765832](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765832)

Others with a stated gain over a public base
- cosmorin 0.532 (+0.001 on 0.531): ranks 2-25 only, rank 1 locked, 12-scorer hybrid Z-RRF (0.75·z + 0.25·RRF k=4),
  55% 8 self-trained scorers + 45% jnliang V10/V9/V7-CP/V11, per-move library shield tau 0.80 —
  [T766560](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766560); [T766558](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766558)
- sanpier 0.531 (+0.004 over 0.527): neural rank-1 swap on lists where ICEBERG/GLACIER scored nothing, 4/4 neural
  agreement, cap 15 lists — [sanpier notebook](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap)
- kozykappa NPX (+0.004, 0.501 -> 0.505 on an older base): LightGBM p(natural product | structure), positives
  COCONUT/LOTUS/NPAtlas, negatives non-NP enveda-180, stereo-free Morgan + Fsp3/ring/heteroatom features; ranks 2-25
  score −1.5·ln(rank) + 0.35·clip(logit p, −4, 4); rank 1 changes only if leader p < 0.02 and not in any NP table
  while a table-listed NP with p > 0.6 is in ranks 2-5. Dead ends he reports: test-matched APRIOR retrain, final
  clean-up pass, MassBank/GNPS local validation (disagreed with LB). Open ideas: np_pathway family prior from the 250
  examples — [T761171](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761171)

### Inferences
- The disclosed differences of the 0.537-0.558 teams are all forward-simulation or embedding models trained or
  fine-tuned on train.parquet (timsTOF): SpectraAI's own forward model, winwinwin's ICEBERG intensity head and
  FIORA negative-mode fine-tune, Team "Zero." 5-fold DreaMS-GINE and FIORA-PosNeg (0.531 only). The common theme is
  a timsTOF-adapted forward model, especially for negative mode and for lists ICEBERG/GLACIER cannot score.
- DragonDu is the only gold-line team that names a new candidate source (ISDB-LOTUS = CFM-ID 4 spectra of ~LOTUS
  structures). That targets truths absent from the candidate lists, which this repo estimates as the largest loss
  term (~0.39 of MRR).
- Long "kitchen-sink" lists (winwinwin, CHU1PC) score only 0.537-0.538, so listing an asset says little about using it.

### Gaps
- No team states the gain of ISDB-LOTUS, the forward-model fine-tunes, or any single component.
- What heliosli denovo-v3 / rt-np / joint-ranker, srinath2495 timsTOF-NP weights, romantamrazov spectral-parallax,
  pablodiegoo forensic priors contain was not checked here (dataset cards not read).

## 3. External datasets and models declared across disclosures (what each is)

### Takeaway
About 55 disclosure posts exist (12-03 to 12-09). The union of declared assets is below. Items marked * appear only
in posts of teams at or above 0.535.

### Cited Findings
- Forward/in-silico spectrum models: ICEBERG 2.1 and GLACIER (coleygroup/ms-pred, MassSpecGym checkpoints, MIT);
  FIORA-OS v1.0.0 (BAM, MSnLib-only weights, CC BY 4.0)*; CFM-ID 4.0*; FraGNNet*; MIT ICEBERG PubChem in-silico atlas
  (iceberg-ms.mit.edu, ~91M predicted spectra)* — [T765446](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765446); [T765678](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765678); [T765832](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765832)
- Spectrum embedders / inverse models: DreaMS SSL (Zenodo 10997887, host-approved in 760397); MIST (Zenodo 23303289
  MSG no-aug; Zenodo 8316682 CANOPUS); UltraMS unsupervised/search (Zenodo 23966051, Apache-2.0)*; MS2DeepScore 2.0;
  DiffMS (Zenodo 15122968) and FRIGID (Zenodo 19685145) de novo generators; DualLGD (Zenodo 20281201); MS-GPT
  (flyfish666, viki623) de novo SMILES; NPClassifier; TabPFN v2* — [T765446](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765446); [T765678](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765678); [T765745](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765745)
- Spectral libraries: MassBank (harmonized, 2026.11), MoNA, GNPS (incl. GNPS-NIST14-MATCHES, which the host said
  is permitted in 763616 per CHU1PC/winwinwin), MassSpecGym, MSnLib v7/v8, FragHub, MultiMS2 (Zenodo 17417089),
  harmonized GNPS+MSG (Zenodo 20042904), Enveda-180 Zenodo v1/v2 (20436851 / 21346580, ~3,719 out-of-train
  structures / ~14.5k spectra with CCS and RT), TIMS-Bench (Zenodo 20816379, timsTOF), ISDB-LOTUS v5 —
  [T765678](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765678); [T765066](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765066)
- Structure catalogs / priors: PubChem (CID-SMILES/Mass/InChIKey + SID/PMID counts), PubChemLite (Zenodo 24777699,
  2026-11-27), COCONUT 2.0 (09/11-2026), LOTUS (Zenodo 19360665), NPAtlas v2024_09, ChEBI 255, LIPID MAPS
  2026-11-30, HMDB, ChEMBL, EPA DSSTox, Rhea reaction SMILES*, 67M NP-like DB (Tay et al. 2023)*, ishankarnick 47.7M
  virtual NP tier (vt0/vtlp/vtpid) — [T765678](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765678); [T766292](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766292)
- Explicitly excluded by several teams: NIST, MS2Forge (removed 11-29), ZINC-trained ChemBERTa, Mcule;
  Oleh RCL dropped analog_ranker3.txt and bgunshui scorer-v2 for lacking training code — [T765446](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765446); [T765179](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765179)
- Host stance (as quoted by participants): no per-dataset approvals; any artifact must be reproducible from training
  code + permitted data "within a reasonable delta"; NIST data and NIST-derived weights prohibited (750330) —
  [T762314](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762314); [T764288](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/764288)

### Inferences
- Assets that are in top-team lists but not in the 0.531 stack: ISDB-LOTUS candidates, FIORA-OS (timsTOF negative
  fine-tune), ICEBERG intensity head on train, UltraMS, MIST, own MSG-pretrained forward model, Rhea/67M-NP sources.

### Gaps
- Which listed assets are actually active in each team's best run is stated by none of them.

## 4. Candidate generation for absent truths, formula/adduct, whole-test-set use, NP priors

### Takeaway
Only fragments: DragonDu adds ISDB-LOTUS as a candidate source; CHU1PC names Rhea biotransformation rules and a
67M NP-like DB; winwinwin and others list FRIGID/DiffMS/MS-GPT de novo generators and heliosli "denovo"; Edwin's
Alphafill (rank ~1165, 0.531) publishes ion hypotheses. Whole-test-set use appears only as the public N-1c
within-test molecular network. No top team describes a formula/adduct trick.

### Cited Findings
- ISDB-LOTUS "used as an extra candidate source" — [T765672](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765672)
- FRIGID "optional evaluated candidate for Class 3 generation"; Rhea "optional enzymatic biotransformation rules";
  67M NP-like DB as "structure retrieval/prior catalog" — [T765678](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765678)
- Hemanth Chengi (0.532): MS-GPT "prospective de-novo SMILES candidate generation through Dec 14" — [T765745](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765745)
- Edwin Hauwert "Alphafill" dataset develuse/casmi26-alphafill-2d, posted 12-10: files alphafill_ion_hypotheses.parquet
  (313 KB), alphafill_seven_frames.parquet, alphafill_structure.parquet, seven_frames_audit.csv (2 MB),
  manifest_public.json; title "AlphaFill-2D ligands in 7 frames"; post text is only "feel free to explore" —
  [T766605](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766605); [dataset](https://www.kaggle.com/datasets/develuse/casmi26-alphafill-2d)
- Same author (develuse) on 12-10 also published "CASMI26 27cat: 100k-leaf chemical taxonomy" (194 MB) —
  [dataset](https://www.kaggle.com/datasets/develuse/casmi26-27cat)
- Within-test networking in public stacks: "Omni-Adduct N-1c: Within-Test Molecular Network & timsTOF Mass Gu[ard]"
  in the 0.509-0.520 public lineage — [guiwuer kz535 notebook](https://www.kaggle.com/code/guiwuer/casmi26-kz535-nlrrf)
- NP prior: dmitriigluzdov NP knowledge table (LOTUS + NPAtlas) and PubChem popularity prior (ln(1+SID) + ln(1+PMID),
  library match, NP membership; "+0.0083 MRR" on its NP panel benchmark) are inputs of SpectraAI and DragonDu —
  [T765430](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765430); [kz550apex notebook text](https://www.kaggle.com/code/guiwuer/casmi26-kz550apex-sov)
- A user notes the leakage trap: random validation splits make near-matches look stronger; compound-split showed
  Class 2 matters more — [T765533](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765533)

### Inferences
- If DragonDu's +0.015 over 0.531 comes mostly from ISDB-LOTUS, it is a candidate-recall gain: CFM-ID spectra of
  LOTUS structures give retrieval hits for NP truths absent from PubChem/catalogue lists. Unverified.

### Gaps
- Nobody discloses how candidates for class-3 truths are made in a run that scores, or any joint test-set decoding.
- Alphafill content and its effect are unknown (not downloaded per instructions).
