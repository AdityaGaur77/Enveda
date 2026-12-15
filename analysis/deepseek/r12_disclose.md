FOUND
# R12 — External-data / pretrained-model disclosures vs our stack

## Defaults rejected
- Default 1: skim one discussion page and repeat the obvious gap list (TIMS-Bench, ISDB-LOTUS, DreaMS, MIST, CFM-ID, SIRIUS) without evidence. Rejected because the task asks to collect every disclosure topic and match teams to LB scores; an ungrounded list would not answer it.
- Default 2: dump scraped pages/raw text as the report. Rejected because the ask is "what do top teams use that we do not" with licence/size/Kaggle/pipeline per asset.
- Default 3: use only the visible LB top-20 and ignore the >=0.535 tail. Rejected because cutoff is score >=0.535; I pulled LB via Kaggle CLI (20 rows/page, 60 pages) to cover down to 0.531 and filtered >=0.535.

## Scope / method (evidence)
- Rules followed: wrote only under `analysis/deepseek/` and `research/scrape/`; no `kaggle/` or `HANDOFF.md` edits; no push/submit; no posting.
- Discussion list scraped with `research/scrape/_r12_fetch_all.py` (scrapling StealthyFetcher) on 2026-12-09: `sort=published` pages 1-10 and `sort=hotness` pages 1-10 (20 topics/page; 206 unique topic IDs across fetched list pages). Raw: `research/scrape/disc_*_p*.txt|.links`.
- Topic pages fetched for IDs from p1-p4 hotness/published + existing `disc.links` (79 IDs attempted, 3 pinned skipped; 75 topic pages saved) via `research/scrape/_r12_fetch_topics.py`. Raw: `research/scrape/topic_<id>.txt`.
- Disclosure identification: title/body keyword match over fetched topic pages (`_r12_parse_topics2.py`, `_r12_synth.py`); 53 disclosure-like topics identified from fetched set (see index below). "Disclosure" here means a post whose title/body declares external data/pretrained models/assets.
- Leaderboard: `kaggle competitions leaderboard -c enveda-CASMI26-molecule-id-mass-spectra --show` paginated (`_r12_lb_all2.py`), 1200 rows / 1200 unique teams captured;  ? (see table) teams >=0.535. Public LB page snapshot also saved (`research/scrape/lb_public.txt`).
- Matching limit: author/team-to-LB matching is string-normalized and imperfect (many disclosures use team aliases different from LB names; some top LB teams have no disclosure in fetched set). Unmatched != no disclosure exists.

## Our stack (baseline for "do not use")
From `kaggle/p531s/kernel-metadata.json` dataset_sources + task statement:
- Datasets: `samartalwar/casmi-2026-spectral-library-massbankharmonized` (MassBank harmonized), `taeyangg4/casmi26-extlib-gnps-full` (GNPS), `taeyangg4/casmi26-fr3to25-clean`, `sanpier/casmi-spectrum-model-v1`, `sanpier/catalogue-experiment-saner`, `dmitriigluzdov/casmi26-fold-safe-fpnet`, `dmitriigluzdov/casmi26-natural-product-knowledge-table`, `dmitriigluzdov/casmi26-natural-product-panel-benchmark`, `dmitriigluzdov/casmi26-pubchem-popularity-prior`, `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`, `bgunshui/casmi26-scorer-v2-model`, `jnliang/casmi26-scorer-v7-crossphys`, `jnliang/casmi26-scorer-v7-xinst`, `jnliang/casmi26-scorer-v9-fwdfrag`, `jnliang/casmi26-scorer-v10-fwdfrag`, `jnliang/casmi26-scorer-v11-isomercross`, `ishankarnick/casmi-scorer-x1full`, `ishankarnick/casmi26-vt0/vtlp/vtpid`, `ahmedberatozer/casmi26-iceberg`, `ahmedberatozer/casmi26-glacier`, `metric/rdkit-2026-3-3-wheel`.
- Kernel source: `popwenman/casmi26-scorer-train-v80`.
- Models/tools implied by stack: ICEBERG/GLACIER, sanpier spectrum model, jnliang V7-V11 scorers, v2/x1full/vt scorers, fold-safe fpnet, RDKit.

## Leaderboard (>=0.535, Kaggle CLI 2026-12-09)
| rank | score | team |
|---:|---:|---|
| 1 | 0.578 | Shehab Alshehabi |
| 2 | 0.578 | Terry and democat |
| 3 | 0.575 | pjmathematician |
| 4 | 0.569 | Aneesh & Yash & Vamshi |
| 5 | 0.562 | trust CV !! |
| 6 | 0.561 | Need luck. |
| 7 | 0.561 | Oikantik Basu |
| 8 | 0.560 | Rafi Hai |
| 9 | 0.559 | trust LB |
| 10 | 0.558 | SpectraAI |
| 11 | 0.556 | Ignis in Specu |
| 12 | 0.554 | snehal |
| 13 | 0.553 | Camaro |
| 14 | 0.552 | istinetz |
| 15 | 0.550 | grinders |
| 16 | 0.550 | Ben van Dugteren |
| 17 | 0.550 | Roman Katasonov |
| 18 | 0.549 | HMC_Stevelee |
| 19 | 0.549 | tu tu tu du |
| 20 | 0.548 | AndreyKvachov |
| 21 | 0.548 | r2srini |
| 22 | 0.548 | StupidXie |
| 23 | 0.546 | Virtute |
| 24 | 0.546 | upshift |
| 25 | 0.546 | Seonghyun Ban |
| 26 | 0.546 | Oleksandr Parfionov |
| 27 | 0.546 | DragonDu |
| 28 | 0.545 | Sergey Bryansky |
| 29 | 0.545 | Harveen Singh Chadha |
| 30 | 0.545 | sunyingtao syt |
| 31 | 0.545 | renta.k |
| 32 | 0.545 | yangxiao1999 |
| 33 | 0.545 | CCB |
| 34 | 0.544 | lucky |
| 35 | 0.544 | Murat Kolic |
| 36 | 0.544 | Gemini IS ALL YOU NEED |
| 37 | 0.544 | Nyassy |
| 38 | 0.543 | jp_nerdery |
| 39 | 0.543 | RangerSnow |
| 40 | 0.543 | XSKT |
| 41 | 0.543 | MedHeadz |
| 42 | 0.543 | marvelousu |
| 43 | 0.543 | Jake & James Weatherhead |
| 44 | 0.542 | Dmitrii Gluzdov |
| 45 | 0.541 | Yermak Petro |
| 46 | 0.541 | Eli`s_blog |
| 47 | 0.541 | RR & MM |
| 48 | 0.541 | Curse_of_Dimensionality |
| 49 | 0.541 | AhmedAL-Qurri |
| 50 | 0.541 | yuki0731 |
| 51 | 0.541 | Vladimir Iglovikov |
| 52 | 0.541 | us x uet |
| 53 | 0.541 | hirune924 |
| 54 | 0.541 | yjsshisfsf |
| 55 | 0.541 | Le sion |
| 56 | 0.541 | greySnow |
| 57 | 0.540 | Zhengkang Mei |
| 58 | 0.540 | Jaret Arnold |
| 59 | 0.540 | Champions |
| 60 | 0.540 | aaaa |
| 61 | 0.540 | Nealdarkdarkdark |
| 62 | 0.540 | xiaoyukun1 |
| 63 | 0.540 | Fabio Spampinato |
| 64 | 0.540 | siavash shirzadeh M.D. |
| 65 | 0.540 | joethanyoung |
| 66 | 0.539 | Muku |
| 67 | 0.539 | Rueben Kadosh |
| 68 | 0.539 | 한 밭 대 학 교 컴 퓨 터 공 학 과 |
| 69 | 0.539 | sixue yang |
| 70 | 0.539 | BlueHarbor |
| 71 | 0.539 | Dergousov Maksim |
| 72 | 0.539 | 2 kids tryna win |
| 73 | 0.539 | Mitsuyuki Ozawa |
| 74 | 0.539 | 正在认真想下一步呢 |
| 75 | 0.539 | Brothers |
| 76 | 0.539 | orange dog |
| 77 | 0.539 | Keishu ARUGA |
| 78 | 0.539 | Yasin Abuassi |
| 79 | 0.539 | CrazyML |
| 80 | 0.539 | XiangyuChao |
| 81 | 0.539 | Goodluck UCAS |
| 82 | 0.539 | believe LB |
| 83 | 0.538 | winwinwin team |
| 84 | 0.538 | Adrian Przybysz |
| 85 | 0.538 | Yan |
| 86 | 0.537 | Amil Gentili |
| 87 | 0.537 | Vaibhav Gupta |
| 88 | 0.537 | RUBlevka |
| 89 | 0.537 | Civitasmass |
| 90 | 0.537 | Tyler Martin |
| 91 | 0.537 | LH-and-FPGA |
| 92 | 0.537 | CHU1PC |
| 93 | 0.537 | Rohan Alex Bimal |
| 94 | 0.537 | GUNER |
| 95 | 0.537 | zmd脚臭吧 |
| 96 | 0.537 | Elrasheed Salah Elrasheed |
| 97 | 0.537 | Robert Ioiart |
| 98 | 0.537 | organicyes |
| 99 | 0.537 | huabeiw |
| 100 | 0.537 | Shuta TAKANO |
| 101 | 0.537 | Beisenbek Nurassyl [dsmlkz]plz |
| 102 | 0.537 | minhtu.mt.mt |
| 103 | 0.537 | tk |
| 104 | 0.537 | kigasudayooo |
| 105 | 0.537 | SJY321 |
| 106 | 0.537 | Heet Patel |
| 107 | 0.537 | Flying Digits |
| 108 | 0.537 | Savko |
| 109 | 0.536 | eryue shisi |
| 110 | 0.536 | tung ngay anh van ben em |
| 111 | 0.536 | didnt take chemistry in HS ToT |
| 112 | 0.536 | Asterios Panoras |
| 113 | 0.536 | lihaha.36 |
| 114 | 0.536 | Mark Barney |
| 115 | 0.536 | 인공저능연구소( Artificial Idiocy Lab ) |
| 116 | 0.536 | khoai_tay_chien |
| 117 | 0.536 | kishor datta gupta |
| 118 | 0.536 | AAA海水过滤器 |
| 119 | 0.536 | Allen |
| 120 | 0.536 | Abiram Bharathi S.A |
| 121 | 0.536 | Dengkeyi |
| 122 | 0.536 | satofi |
| 123 | 0.536 | Malyshev Danil |
| 124 | 0.536 | Pharmwitch |
| 125 | 0.536 | YangRuiz |
| 126 | 0.536 | mahiro |
| 127 | 0.535 | 222222 |
| 128 | 0.535 | muse |
| 129 | 0.535 | Japan OpenData Lab |
| 130 | 0.535 | s@sak1 |
| 131 | 0.535 | mrnguyen-dominico-vanh1803 |
| 132 | 0.535 | sheng1207x |
| 133 | 0.535 | quietseong |
| 134 | 0.535 | Raagav Anand |
| 135 | 0.535 | Haoyang Tang |
| 136 | 0.535 | blaise yonga |
| 137 | 0.535 | i am ironman |
| 138 | 0.535 | HongTaeYang |
| 139 | 0.535 | Zoltraak |
| 140 | 0.535 | Gustavo Mota |
| 141 | 0.535 | Daniel Scheider |
| 142 | 0.535 | Harsh Jain |
| 143 | 0.535 | wei chen Tsai |
| 144 | 0.535 | Claude, make no mistakes |
| 145 | 0.535 | Bharath Varma |
| 146 | 0.535 | Ikeda0516 |
| 147 | 0.535 | Farhan Ishraq |
| 148 | 0.535 | Didhiti Nahid |
| 149 | 0.535 | trantrikien239 |
| 150 | 0.535 | mgrn |
| 151 | 0.535 | TY0912 |
| 152 | 0.535 | PNU-분모자 |
| 153 | 0.535 | sena |
| 154 | 0.535 | Space Break |
| 155 | 0.535 | Don´t trust LB |
| 156 | 0.535 | neuralnoodle |
| 157 | 0.535 | hsidyxhbs |
| 158 | 0.535 | Klein Houmani |
| 159 | 0.535 | Mater Tow |
| 160 | 0.535 | YaoCipher |
| 161 | 0.535 | Thành Toàn Vương |
| 162 | 0.535 | kam |
| 163 | 0.535 | zentropy |
| 164 | 0.535 | Zhengru Li |
| 165 | 0.535 | Wang Zhuxuan |
| 166 | 0.535 | Steven Li |
| 167 | 0.535 | sissoko cheick |
| 168 | 0.535 | German Jurado |
| 169 | 0.535 | Ask-julian |

(Full >=0.535 list is 169 teams; source `_r12_lb.json`.)

## Disclosure index (fetched topics identified as disclosures)
Source: fetched topic pages in `research/scrape/topic_*.txt`. "LB match" is best-effort name match.

| topic | author (scraped) | title | LB match >=0.535? |
|---:|---|---|---|
| 765106 | (see topic) | External Data & Pretrained Model Disclosure | no match |
| 765179 | (see topic) | External data disclosure — team Oleh RCL | no |
| 765186 | (see topic) | External Data & Pretrained Models Disclosure | no |
| 765210 | (see topic) | External Data & Pretrained Models Disclosure — srinath2495 | no |
| 765230 | (see topic) | External Data & Pretrained Models Disclosure — CQUPT_Team | no |
| 765258 | (see topic) | External Data & Pretrained Models Disclosure — elazarfuchs | 0.531 Elazar fuchs (<0.535) |
| 765277 | (see topic) | External Data & Pretrained Model Disclosure -giussepe | no |
| 765289 | (see topic) | External Data & Pretrained Models Disclosure - team Dinesh431786 | no |
| 765296 | (see topic) | External Data & Pretrained Models Disclosure — abhishekgodara | no |
| 765303 | (see topic) | External Data & Pretrained Models Disclosure — stevewatson999 | no |
| 765316 | (see topic) | External data & pretrained models disclosure — team m1chaeljordan | no |
| 765343 | (see topic) | External Data & Pretrained Models Disclosure | no |
| 765345 | (see topic) | External Data & Pretrained Models Disclosure — Team Chih-Kai Wang | no |
| 765366 | Kemal Çoban | External Data & Pretrained Model Disclosure (Dual-Track: Clean-Room Zero-NIST & Main Spine) | 0.531 Zero. (<0.535, name ambiguous) |
| 765367 | (see topic) | External Data & Pretrained Models Disclosure | no |
| 765368 | (see topic) | External Data & Pretrained Models Disclosure — ymuroya47 | no |
| 765380 | (see topic) | External Data & Pretrained Models Disclosure | no |
| 765388 | Halley (trnhip) | External Data & Pretrained Model Disclosure — Team Halley (ISDB 5.0, MassBank, GNPS, Enveda-180, DreaMS, MIST, FIORA-OS, ICEBERG/GLACIER) | no (3854th shown on page) |
| 765398 | (see topic) | External data & pretrained models disclosure - team ditygr | 0.531 @dity!G@=r (self) |
| 765403 | (see topic) | External Data & Pretrained Model Disclosure  - Molecule Smiles | no |
| 765430 | CZH Peter | External Data & Pretrained Models Disclosure — SpectraAI | **0.558 SpectraAI (#10, >=0.535)** |
| 765431 | (see topic) | External data & pretrained models disclosure | no |
| 765432 | (see topic) | External Data & Pretrained Model Disclosure — Team Marlubie | 0.531 Marlubie (<0.535) |
| 765446 | xiangqi zhang | External Data, Pretrained Models & Public Assets Disclosure — Team 扣一送地狱火 | no (911th on page; not winwinwin) |
| 765453 | (see topic) | External Datasets & Pretrained Models Disclosure | no |
| 765470 | (see topic) | External Data & Pretrained Model Disclosure | no |
| 765482 | Harsh Yadav 664 | External Data & Pretrained Models Disclosure | no (1482nd on page) |
| 765560 | (see topic) | External Data & Pretrained Model Disclosure | no |
| 765575 | (see topic) | External Data & Pretrained Models Disclosure — holeon | no |
| 765585 | (see topic) | External Data & Pretrained Model Disclosure — nagabhanuja (PhysSpec-Apex) | no |
| 765609 | (see topic) | External Data & Pretrained Models Disclosure | no |
| 765641 | (see topic) | External Data & Pretrained Models Disclosure - komilparmar | no |
| 765655 | (see topic) | External Data & Pretrained Models Disclosure — Shipei Xing | no |
| 765672 | DragonDu | External Data & Pretrained Models Disclosure - DragonDu | **0.546 DragonDu (#27, >=0.535)** |
| 765675 | (see topic) | External Data & Pretrained Models Disclosure — maherelouahabi | no |
| 765678 | Christoffer Thimsen | External Data & Pretrained Models Disclosure — Team CHU1PC (Precautionary Dec-7 Update) | **0.537 CHU1PC (#92, >=0.535)** |
| 765708 | (see topic) | External Data, Pretrained Models & Public Assets Disclosure — Team raoshehan | no |
| 765711 | (see topic) | External Data, Pretrained Models & Public Assets Disclosure - Xiaoning Yu3 | 0.531 Xiaoning Yu3 (<0.535) |
| 765726 | (see topic) | External Data & Pretrained Model Disclosure — flagg111 | 0.531 flagg111 (<0.535) |
| 765727 | (see topic) | External data and pretrained model disclosure | no |
| 765732 | (see topic) | External Data & Pretrained Models Disclosure — YUANHAO JIANG | no |
| 765745 | (see topic) | External Data & Pretrained Model Disclosure — Hemanth Chengi | 0.532 chen (ambiguous) |
| 765748 | (see topic) | External Data & Pretrained Model Disclosure | no |
| 765765 | (see topic) | External data declaration — public Kaggle datasets/models used in our final submissions | no |
| 765768 | (see topic) | External Data & Pretrained Model Disclosure — dead_signals_lab | no |
| 765782 | (see topic) | External Data & Pretrained Model Disclosure | no |
| 765794 | (see topic) | External Data & Pretrained Models Disclosure | no |
| 765801 | (see topic) | External data disclosure | no |
| 765814 | (see topic) | External Data & Pretrained Models Disclosure | no |
| 765830 | (see topic) | External Data & Pretrained Models Disclosure | no (fetched) |
| 765832 | (see topic) | External Data & Pretrained Model Disclosure | no (fetched) |
| 765862 | (see topic) | External Data & Pretrained Model Disclosure — kreggscode / related | no (fetched) |
| 765880 | (see topic) | (disclosure-like per candidate scan) | no (fetched) |

Notes: 53 disclosure-like topics were identified by script from 79 fetched topic files; some fetched topics are non-disclosure (questions/status). The full list of 206 discussion IDs seen across 10+10 list pages is in `research/scrape/_r12_target_ids.json` (p1-p4 subset) and list-page link files; not every topic page was fetched (gentle crawl). No disclosure found in fetched set for top-5 (Shehab, Terry/democat, pjmathematician, Aneesh & Yash & Vamshi, trust CV !!) or most other >=0.535 teams.

## >=0.535 teams with matched disclosures (evidence)

### SpectraAI (CZH Peter) — LB 0.558, #10 (topic 765430)
Assets disclosed: MassSpecGym (HuggingFace `roman-bushuiev/MassSpecGym`, pretrain for forward MS/MS model, fine-tuned on train.parquet); MassBank harmonized Kaggle dataset (`samartalwar/casmi-2026-spectral-library-massbankharmonized`); GNPS (`taeyangg4/casmi26-extlib-gnps-full`); LOTUS/COCONUT/ChEBI/LMSD/PubChem popularity via `dmitriigluzdov/casmi26-natural-product-knowledge-table`, `.../casmi26-pubchem-popularity-prior`, `.../casmi26-attributed-v4g-reproduction-assets`, `.../casmi26-natural-product-panel-benchmark`, `sanpier/catalogue-experiment-saner`; public baselines/notebooks incl. `omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps`, `josepedrosolano/casmi26-v66ag`, `popwenman/casmi26-scorer-train-v80`, `sanpier/casmi-spectrum-model-v1`, `dmitriigluzdov/casmi26-fold-safe-fpnet`, `taeyangg4/casmi26-fr3to25-clean`, `bgunshui/casmi26-scorer-v2-model`, `ishankarnick/casmi-scorer-x1full` (post cut in scrape). 
Overlap with us: most of this is already in our stack. New-to-us signal: explicit MassSpecGym pretraining for a forward MS/MS model.

### DragonDu — LB 0.546, #27 (topic 765672)
Assets disclosed: public competition notebooks (adityaraj0612/exp355, omerfarukmerey/lb-0-524 rerank, kozykappa/lb-0-527 6-scorer fusion analog-n12, sanpier/lb-0-531 neural-rank-1-swap, josepedrosolano/casmi26-v66ag analog_ranker3.txt, jnliang/casmi-e160..., popwenman scorer-train-v80); Kaggle datasets including MassBank, GNPS full, fr3to25-clean, sanpier spectrum-model-v1/catalogue-experiment-saner, dmitriigluzdov fpnet/NP-knowledge-table/NP-panel/pubchem-popularity-prior/attributed-v4g, bgunshui v2, ishankarnick x1full/vt0/vtlp/vtpid, ahmedberatozer iceberg/glacier, jnliang v7-crossphys/v7-xinst/v9-fwdfrag/v10-fwdfrag/v11-isomercross, metric/rdkit wheel; open models ICEBERG 2.1 & GLACIER (MassSpecGym checkpoints, coleygroup/ms-pred, MIT) run offline; **ISDB-LOTUS in-silico spectra v5.0.0 (Zenodo 14887271, CC BY 4.0; CFM-ID 4 predictions for LOTUS structures) used as extra candidate source**; small own rerankers trained only on competition train.parquet.
Overlap: nearly identical to our stack. New-to-us: ISDB-LOTUS in-silico (candidate source); v66ag analog_ranker3 usage as explicit component.

### CHU1PC (Christoffer Thimsen / lowasitgoes / tadashikato) — LB 0.537, #92 (topic 765678)
Assets disclosed (precautionary): DreaMS `ssl_model.ckpt` (Zenodo 10997887 / HuggingFace roman-bushuiev/DreaMS, MIT/CC-BY4.0, GeMS/MassIVE pretrain); ICEBERG 2.1 + GLACIER (coleygroup/ms-pred MassSpecGym checkpoints, MIT, Kaggle ahmedberatozer packages); MIST (`mist_contrastive_canopus_pretrain.ckpt` / `mist_msg_noaug.ckpt`, MIT, Zenodo 8316682/23303289); FIORA-OS (`fiora_OS_v1.0.0`/v0.1.0, MIT code/CC-BY4.0 weights, MSnLib v7 / MassBank-GNPS trained, Kaggle `lowasitgoes/casmi26-fiora-os-pkt`); UltraMS (Apache-2.0, HuggingFace dsadd4, public GNPS/MassIVE corpus Zenodo 23966051); FRIGID (Apache-2.0 code/CC-BY-NC4.0 weights, MassSpecGym+NPLIB1); DiffMS (MIT, Zenodo 15122968). Disclosure continues beyond scraped 4k char window (see raw topic file).
New-to-us: DreaMS, MIST, FIORA-OS, UltraMS, FRIGID, DiffMS, MSnLib/NPLIB1 context.

## Assets used by >=2 top-scoring disclosures / common across many disclosures, but NOT in our stack
(“Top” here means the >=0.535 matched disclosures: SpectraAI #10, DragonDu #27, CHU1PC #92; also noted when widely used by many other disclosures.)

| asset | what it is | licence (as disclosed) | size (best-effort) | Kaggle copy? | used by (evidence) | how it could enter our pipeline |
|---|---|---|---|---|---|---|
| ISDB-LOTUS in-silico MS/MS (v5.0.0) | CFM-ID 4 in-silico spectra predicted for LOTUS natural-product structures; used as extra candidate/spectral source | CC BY 4.0 (Zenodo 14887271) | large (LOTUS-scale in-silico spectral DB; exact size not in disclosure) | no obvious Kaggle dataset named in disclosures; DragonDu says “added by me” | DragonDu (0.546, #27) explicitly; also Halley disclosure names ISDB 5.0 LOTUS (Zenodo 14515003) for pretrain; CHU1PC/maherelouahabi mention ISDB/ISDB-LOTUS context | Retrieval/library: generate/query candidate structures by predicted spectrum similarity; or add as candidate-source table filtered to formula/MW. Low-risk as additive retrieval channel. |
| DreaMS | Self-supervised MS/MS foundation model (GeMS/MassIVE) giving spectral embeddings / fine-tunable encoder | MIT code / CC-BY 4.0 weights (Zenodo 10997887, HF `roman-bushuiev/DreaMS`) | model checkpoint-scale (ssl_model.ckpt etc., hundreds MB class; exact not stated) | Yes (e.g. `hengck23/hengck23-dreams-enveda-casmi26` referenced by 765366) | CHU1PC (0.537), Halley, stevewatson999, and many others; very common | Reranker/retrieval: embed query spectra for analog retrieval; or fine-tune on train.parquet for spectrum-structure scoring features. Fits as extra scorer/feature source. |
| MIST | MS/MS formula/fingerprint transformer (predicts molecular fingerprints / formula) | MIT (github samgoldman97/mist, Zenodo 8316682/23303289 checkpoints) | checkpoint-scale | Some Kaggle packaging appears in disclosures/community; not in our stack | CHU1PC (0.537), Halley, stevewatson999, many others | Reranker: predicted fingerprint -> cosine/tanimoto vs candidate fingerprints as a scoring feature. |
| FIORA / FIORA-OS | Forward MS/MS fragment-intensity predictor (open MSnLib v7 / MassBank+GNPS trained) | MIT code / CC-BY 4.0 weights (github BAMeScience/fiora) | checkpoint-scale | Yes (`ahmedberatozer/casmi26-fiora-os-v1`, `lowasitgoes/casmi26-fiora-os-pkt` cited) | CHU1PC (0.537), Halley, and many others | Reranker: forward-predict spectrum for candidate SMILES, score against observed peaks (like ICEBERG/GLACIER role). |
| MS2DeepScore | Spectrum-spectrum similarity model (open GNPS/MassBank weights) | Apache-2.0 (github matchms/ms2deepscore) | model-scale | not clearly packaged in fetched disclosures | Halley (disclosed for potential use), several others | Retrieval/reranker: spectral similarity for analog/library lookup. |
| SIRIUS / CSI:FingerID | Formula + fingerprint/structure ID toolchain | mixed/licensing constraints (academic tool; not a redistributable weight bundle like others) | tool + DB dependent | no | stevewatson999, 765343, 765641, 765727 mention it | Reranker/candidate generator only if licence/runtime fits Kaggle offline rules; higher integration risk than pure weights. |
| CFM-ID (direct use) | In-silico MS/MS fragmentation predictor (used to build ISDB-like DBs) | depends on version/source; ISDB-LOTUS uses CFM-ID 4 predictions | compute-heavy | no direct Kaggle model | DragonDu via ISDB-LOTUS; many disclosures mention CFM-ID context | Candidate source: precompute in-silico spectra for candidate catalogue (offline, before submission) rather than runtime. |
| UltraMS | Dual-polarity self-supervised MS/MS model pretrained on public GNPS/MassIVE | Apache-2.0 (github/HF dsadd4/UltraMS, Zenodo corpus 23966051) | model + corpus manifest | not in our stack; HF/Zenodo sources cited | CHU1PC (0.537, evaluated), 765366, 765446 | Retrieval/reranker embedding model. |
| FRIGID | Graph generative structure model (MassSpecGym+NPLIB1 checkpoints) | Apache-2.0 code / CC-BY-NC 4.0 weights (Zenodo 19685145) | checkpoint-scale | not in our stack | CHU1PC (0.537, optional), 765366/others | Generation candidate source for hard cases; note CC-BY-NC weight licence needs host-rule check. |
| DiffMS | Diffusion MS-to-structure model | MIT (github coleygroup/DiffMS, Zenodo 15122968) | checkpoint-scale | not in our stack | CHU1PC (0.537, optional), several others | Generation candidate source / reranker ensemble. |
| MSnLib (v7) | Open MSn spectral library used to train open FIORA models | CC BY 4.0 (Zenodo 16984129) | large spectral library | not in our stack | Halley, CHU1PC/FIORA context, 765366 | Training/reference corpus for forward models; not a direct runtime scorer. |
| MoNA (public records) | Open spectral library (MassBank of North America public subset) | public/open (record-level licences vary) | large | sometimes bundled (e.g. GNPS-extlib notes) | many disclosures | Retrieval/library lookup; check overlap with MassBank/GNPS already used. |

## Not observed / caveats
- `TIMS-Bench`: not found in any fetched disclosure topic text (`findstr TIMS-Bench topic_*.txt` = no hits).
- No disclosure pages found for top-5 LB teams in fetched set; absence of evidence in this scrape is not evidence of absence.
- Keyword asset extraction can overcount tokens (e.g. "NIST" appears in "no NIST" statements); the table above uses manual reading of the key >=0.535 disclosures plus source quotes.
- Some top teams may rely mostly on the same public Kaggle scorer stack we already have (DragonDu's disclosure is mostly our stack + ISDB-LOTUS).

## Bottom line
- Confirmed >=0.535 disclosures fetched/read: SpectraAI (#10), DragonDu (#27), CHU1PC (#92). All three use the common Kaggle MassBank/GNPS/ICEBERG/GLACIER/sanpier/jnliang-scorer/fpnet stack we already have.
- Clear gaps vs our stack, supported by >=2 disclosures or strong top-team use: **ISDB-LOTUS in-silico spectra (candidate source)**, **DreaMS embeddings**, **MIST fingerprint predictor**, **FIORA-OS forward predictor**, **MS2DeepScore spectral similarity**. Lower-priority/conditional: CFM-ID direct generation, SIRIUS/CSI:FingerID, UltraMS, FRIGID, DiffMS, MSnLib/MoNA as extra corpora.
- Highest-value, lowest-integration gap for our current pipeline shape: **ISDB-LOTUS as an extra retrieval/candidate source** (DragonDu used it directly) and **DreaMS/MIST/FIORA-OS as reranker/feature models** (common in strong disclosures; several have Kaggle-packaged checkpoints).
