# Public spectrum → structure de novo generators — what can actually be run

Researched 2026-11-29 from public sources only; nothing from this repository was
sent anywhere. Rule applied throughout: **a paper claim is not a link.** Every
"weights" cell below was checked against the repo README / the deposit's own
file list, not the abstract.

Target environment (assumed for every verdict): **Kaggle notebook, no internet at
scoring time, one T4 16 GB, 9 h session of which ~2 h free**, ~400 molecules /
1,213 spectra. Kaggle's image is Python 3.10 or 3.11 (never 3.9 — confirm with
`import sys; print(sys.version)` on the actual kernel), so anything pinned to 3.9
is a *porting* job, not a blocker, as long as it is pure Python.

## The table

| Model | Repo | Licence | Weights downloadable RIGHT NOW | Weight size | Python / torch | Compiled ext. | Formula? | Reported top-1 (MassSpecGym / NPLIB1 / CASMI) | Inference time |
|---|---|---|---|---|---|---|---|---|---|
| **FRIGID** (2026) | `coleygroup/FRIGID` | Apache-2.0 | **YES.** README → Zenodo `23543494`, `frigid_pretrained_checkpoints.tar.gz` (DLM + 4 ICEBERG ckpts); MIST encoder separate, Zenodo `23303289`, `mist_{msg,canopus}_aug.ckpt` | **2.61 GB** + 289 MB MIST | 3.10, torch 2.x | `ms-pred` (ICEBERG) installed from source + PyG stack; no custom CUDA ext declared | **yes** (formula + MIST 4096-bit FP) | **9.05 % / 14.16 %** (revised). *Previous 18.3 / 25.0 % withdrawn by the authors for test-set leakage* | **6.58 s**/spectrum base, **41.3 s** with 10 refinement rounds (RTX 6000 Ada) |
| **MS-BART** (2025) | `OpenDFM/MS-BART` | MIT code, **CC-BY-4.0** weights | **YES.** README → Figshare `30393544`; `model.safetensors` 416 MB + `mist.ckpt` 60 MB | **416 MB** + 60 MB | 3.9 pinned via uv lock (HF-Transformers code → ports to 3.10 trivially) | none | **no** (spectrum → SELFIES; formula only in the separate "formula rerank" variant) | 1.26 % / 7.45 % (FRIGID's harmonised eval); its own paper reports 0.98 % / 7.57 % top-10 on NPLIB1 | not reported; beam decode of a 119 M BART ≈ seconds |
| **MIST + MolForge** (2023–25) | `knu-lcbc/MolForge` (+ `harrylaucngd/MIST-MolForge`) | MolForge **CC BY-SA 4.0** (badge says BY-NC); wrapper unreleased | **YES, but partly via an "anonymised" OSF review link** (`osf.io/dqcwm`, `view_only=…`) for `decoder_molforge.pth`; MIST ckpts Zenodo `15122968`/`23303289`. MolForge's own ckpts also on Google Drive | decoder ≈ 100–300 MB; MIST 289 MB | 3.9 | sentencepiece; none | **no** (FP → SMILES; FP comes from MIST) | **10.73 %** MSG at batch = 1 (**31.75 % was a batched-attention bug**); 3.29 % MSG / 5.62 % NPLIB1 under FRIGID's protocol | beam search over a 26 M-param transformer ≈ seconds |
| **MADGEN** (ICLR 2025) | `HassounLab/MADGEN` | MIT | **YES.** README → Zenodo `17115068`; `msgym.ckpt` and `canopus.ckpt` are listed in the record (67 MB / 40 MB) | **67 / 40 MB** | 3.9, torch 2.x | none (HF transformers) | **no** | 1.31 % / 2.10 % | samples 50–100 molecules × 100–200 steps; not reported, est. 10–60 s |
| **DiffMS** (2025) | `coleygroup/DiffMS` | MIT | **YES.** README → Zenodo `23542112`, `diffms_checkpoints.tar.gz`; MIST Zenodo `23303289` | **795 MB** (+778 MB preprocessed MSG) | 3.9, torch 2.3.1+cu118, PyG 2.3.1 | torch_geometric (pure Python); no custom CUDA ext | **yes** (formula-restricted decoder) | 2.30 % / 8.34 % | **131.2 s**/spectrum (RTX 6000 Ada) — 400 molecules ≈ 15 h before T4 penalty |
| **MS2Forge** (JACS Au 2026) | `huaqiyao/MS2forge` | MIT | **NO.** README: "Model checkpoints are temporarily unavailable…" (Drive link removed) | n/a (46.8 M params ⇒ ~187 MB) | 3.9, torch 2.3.1+cu118, PyG 2.3.1 (cp39-only wheels) | 5 prebuilt PyG wheels, no build on inference path | **yes** | 24.1 % / 31.75 % — best public number, nothing to run | 3.04 h per 17,556 spectra on 8 GPUs ⇒ ~0.6 s/spectrum/GPU-pool |
| **MSNovelist** (2022) | `meowcat/MSNovelist` (archived) | **AGPL-3.0** | Technically: Zenodo `5705830`, `weights-source.zip` 1.0 GB. **But the front-end is dead** — the CSI:FingerID backend was switched off in 2023; only SIRIUS 4.4.29 workspaces are accepted | **1.0 GB** | 3.7 + TensorFlow/Keras `.hdf5` | n/a (Docker image) | **yes** + 3,609-bit CSI FP | 5.40 % NPLIB1 (MIST+MSNovelist) / 0 % MSG; paper: 25 % GNPS, **26 % CASMI 2016** | **<5 min**/spectrum (paper) |
| **SIRIUS 6** (MSNovelist inside) | `bio.informatik.uni-jena.de/software/sirius` | AGPL-3.0 | Software + models downloadable, yes | ~1 GB, Java 21 | Java, not Python | none | **yes** | 26 % CASMI 2016 class | minutes/spectrum ⇒ 400 molecules ≫ 9 h |
| **Spec2Mol** (2023) | `KavrakiLab/Spec2Mol` | BSD-3 | **NO.** README documents install + `predict_embs.py` only; no checkpoint link anywhere | — | 3.7, torch 1.6 | none | no | 0.00 % / 0.00 % (harmonised) | — |
| **MS2Mol** (Enveda 2023) | none | — | **NO.** No repo, no Zenodo, no HuggingFace weights found (EnvedaDark data also unreleased) | — | — | — | no | 21 % close-match on their private EnvedaDark | — |
| **MSGO** (Nat Mach Intell) | `aaronma2020/MSGO` | MIT | **YES but only via Baidu Pan** (`pan.baidu.com/…`, codes `0bfg` / `37it`) — needs an account and a client | unknown | 3.7, torch **1.7.1** | none | optional (`--use_formula`) | no MSG/CASMI number; trained on **CFM-ID pseudo-spectra**, shipped models are PFAS-only and lipid-only | beam 300–500, seconds–minutes |
| **MassGenie** (2021) | none found (paper: "code will be made available in due course") | — | **NO** | — | — | — | no | evaluated on in-silico fragments only | — |
| **JESTR** (2025) | `HassounLab/JESTR1` | MIT | **YES.** README: "We have released the dataset and pretrained weights for the NPLIB1 dataset… weights available both from NPLIB1 as well as from the MassSpecGym dataset" | not listed | 3.x, torch cu118 | DGL | n/a | **not a generator — candidate reranker** | cheap |
| **FraGNNet** (2025) | `FraGNNet/fragnnet` | — | Weights pulled from Weights & Biases; the inference scripts are marked "non-runnable" in the repo | — | 3.x, PyG | PyG | n/a | **forward model (structure → spectrum), not a generator** | 36.0 % top-1 on NIST20 *retrieval*, not generation |
| **FOAM** (DiffMS + PubChem) | no public repo found | — | — | — | — | — | yes | 1.50 % / — (as reported in FRIGID's table) | — |

## Ranked shortlist — downloadable weights *and* runnable on Python ≥ 3.10

| Rank | Model | Why it wins / loses | Kaggle verdict |
|---|---|---|---|
| 1 | **FRIGID-base** | Only downloadable generator in the 10 %+ class (14.16 % NPLIB1, 9.05 % MSG), Python 3.10, Apache-2.0, honest about its own earlier leakage. 6.58 s/spectrum on an Ada card ⇒ ~1.5–2.5 h for 400 molecules on a T4 at the default 128 candidates/round. **Drop to 32–64 candidates and skip ICEBERG refinement** to land near 1 h. | **GO** (conditional on cutting the candidate batch) |
| 2 | **MS-BART** | 416 MB, CC-BY-4.0, plain HF `transformers`, no formula needed, and — uniquely — it is *also* a fingerprint→structure decoder (47.6 % top-1 from a **gold** 4096-bit FP vs 1.1 % from a predicted one, as tabulated in MS2Forge's SI). That gap is exactly the asset this project already half-owns (a 10,226-bit FPNet vector per molecule). Weak as a spectrum→structure model (1.3 % MSG). | **GO** (as a decoder wired to our own fingerprints, not as a spectrum model) |
| 3 | **MIST + MolForge** | Small, fast, well-understood; the "31.75 %" headline is dead (bug; true 10.73 % MSG at batch = 1), but 3.29–10.73 % on MassSpecGym is still 2–8× MADGEN. Weakness: the decoder checkpoint sits behind an **anonymised OSF review link** that may expire, and MolForge is CC BY-SA (share-alike). | **GO with a caveat** — mirror the ckpt the day you get it |
| 4 | **MADGEN** | Cleanest engineering of the lot (MIT, 67 MB, no compiled deps) and the worst accuracy in the class (1.31 % MSG). Its real contribution is the *oracle-scaffold* experiment: 49.0 % top-1 with a gold scaffold vs 4.6 % predicted — evidence that scaffold knowledge, not generation, is the lever. | **NO-GO on value** (fine as a control, not as a rank-1 source) |
| 5 | **DiffMS** | 131 s/spectrum. At 400 molecules that is ~15 h before any T4 penalty. Also 2.30 % MSG. | **NO-GO** (time) |
| 6 | **MSGO** | Baidu Pan + account + PFAS/lipid-only checkpoints trained on CFM-ID pseudo-spectra. Cannot be fetched inside a notebook and is domain-wrong for natural products. | **NO-GO** |
| 7 | **MSNovelist / SIRIUS 6** | Weights exist but the input path (CSI:FingerID 3,609-bit FP + formula) is the *paid/retired* half of the pipeline; minutes per spectrum. | **NO-GO** |
| 8 | **Spec2Mol, MassGenie, MS2Mol, MS2Forge** | No weights, full stop (MS2Forge's were withdrawn in the last month). | **NO-GO** |

## Three things that change the arithmetic

1. **Only FRIGID and MS2Forge are above 10 % top-1, and only FRIGID is downloadable.**
   Everything else in the 1–10 % band is a lottery ticket: at 400 molecules and
   ~40–45 % genuinely novel, a 2 % generator returns <4 correct structures
   *before* any gating, and a 14 % generator returns ~25.
2. **The reported numbers are ±2× unreliable even within one paper.** FRIGID's own
   revision cut its NPLIB1 top-1 from 25.03 % to 14.16 % after removing test-set
   information from MIST training; MIST+MolForge's 31.75 % was a batched-attention
   bug worth 3×. Any plan that assumes a published number will meet reality at
   ~40 % of it.
3. **Formula-conditioned models inherit the crane's recall.** FRIGID and DiffMS
   both need the neutral formula. `formula_crane.py` measured 78 % recall at
   3 ppm on CHNOPS+Cl-eligible rows, so the *end-to-end* ceiling is
   0.78 × 14 % ≈ **11 %** on eligible molecules, and class 3 is ~40–45 % of the
   test set — i.e. ~18 correctly-identified molecules over 400, before gating
   false positives and before the >500 Da collapse (crane recall 51 %, median 48
   candidate formulas).

## Sources

Repo READMEs/LICENEs on `main`/`master` for every row; Zenodo API records
17115068, 23542112, 23543494, 23303289, 5705830; Figshare API 30393544;
FRIGID arXiv 2604.16648 README tables (harmonised cross-model numbers);
MS2Forge SI Tables S9/S15 and README; MIST-MolForge README bug note;
MSNovelist README + Zenodo 5705830 file list; JESTR README; `hassounlab/madgen`
README. Prior local artifact: `analysis/deepseek/ms2forge_feasibility.md`,
`analysis/deepseek/formula_crane.json`.
