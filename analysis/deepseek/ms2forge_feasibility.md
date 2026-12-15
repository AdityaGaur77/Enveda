# MS2Forge feasibility — idea #1 of the CASMI26 report

Researched 2026-11-29 from public sources only. Nothing from this repository was
sent anywhere. Question: can MS2Forge be run inside a Kaggle notebook with no
internet at scoring time, to generate rank-1 structures for the class-3
(no-candidate) region of the CASMI26 test set?

## Answers

| # | Question | Answer |
|---|---|---|
| 1 | Repo URL + licence | `https://github.com/huaqiyao/MS2forge` — **MIT** (`LICENSE`, GitHub metadata `License: MIT`). Created 2026-10-27, 2 stars, 2 commits (initial release + README fix), one author. Accompanying paper: JACS Au 2026, DOI `10.1021/jacsau.6c01423`, published 2026-11-23, article text CC-BY-NC-ND 4.0 (the *paper*, not the code). |
| 2 | Checkpoints: host, size, redistribution | **Not downloadable at all right now.** README, "Model checkpoints": *"Model checkpoints are temporarily unavailable for download while we update and validate the models and develop the accompanying system. Updated checkpoints will be released in a future version."* An older cached copy of the same README said *"All model weights are available on Google Drive"* with a demo in the same folder — that link has been removed from `main`. Size is therefore **unverified**; the paper gives 46.80 M inference-path parameters (11.12 M spectrum encoder + 33.87 M MS2Mol generator + 1.81 M reranker, Table S9), i.e. ~187 MB of fp32 weights, but the asset bundle also carries the pretrained encoder (`shared/checkpoints/encoder/clean_encoder.pth`), optimizer states, `Zms` embedding caches and a FragHub-derived pretraining parquet (`configs/encoder.yml`), so expect single-digit GB, not 200 MB. Redistribution: MIT covers the **code**; the README says *"External datasets, weights and dependencies retain their respective terms"*, so the weights are **not** explicitly licensed. A private Kaggle dataset that re-hosts them is a licence grey area — moot while they are unavailable. |
| 3 | Install dependencies, compiled extensions | Conda env pinned to **Python 3.9.23, PyTorch 2.3.1 + cu118, torch-geometric 2.3.1**, plus five *prebuilt binary* PyG wheels (`pyg_lib 0.4.0`, `torch_scatter 2.1.2`, `torch_sparse 0.6.18`, `torch_cluster 1.6.3`, `torch_spline_conv 1.2.2`) whose URLs in `environment.yml` are **cp39 / linux_x86_64 only**. Also `lightgbm 4.6.0`, `myopic-mces 1.0.0` (the Enveda MCES package), `pulp`, `lmdb`, `easydict`, `tensorboard`, `rdkit 2024.09.4`. **No `setup.py`, no CUDA extension is compiled on the Python path** — `torch_scatter` etc. are exactly why a compiler would otherwise be needed. The only C++ file (`dataclean/graph2mol/carbon_guard.cpp`) is an offline data-cleaning helper, irrelevant to inference. The real friction is version skew: Kaggle images are Python 3.10/3.11 (never 3.9), so every cp39 wheel is unusable and `torch_scatter`/`torch_sparse` must be re-sourced for cp311 from `data.pyg.org` (cp311 wheels exist for torch 2.3.0+cu118 — likely, not verified) or built from source with nvcc at authoring time and vendored as a dataset. Also `pytorch 2.3.1+cu118` itself is a ~2.3 GB download that must be vendored, because the notebook has no internet. |
| 4 | Inference time / GPU memory | **Time: reported.** SI Table S15: 100 trajectories × 20 BFN steps = **3.04 h** for the full benchmark; T=1 costs 0.39 h (0.13×) at top-1 14.39 % vs 18.45 %, T=10 → 1.64 h. The default `sample.py` launches on **8 GPUs** (`--gpus 1` supported). Read against the MSG test size (n = 17,556) that is ~0.6 s/spectrum on 8 GPUs, i.e. ~5 s/spectrum on one GPU → ~35 min for 400 molecules, ~1.7 h for all 1,213 spectra, comfortably inside a 9 h Kaggle session. **GPU memory: not reported anywhere I could find** — 46.8 M parameters, batch 8 × 100 draws; I would budget 8–12 GB and treat 16 GB (P100/T4) as unproven. |
| 5 | Is the molecular formula required? | **Yes, hard requirement.** "MS2Forge generates candidate structures from tandem mass spectra **and molecular formulas**"; test-time heavy-atom nodes are built *"directly from the molecular formula, without reading the reference SMILES"* (§2.6). It also needs a spectrum embedding (`Zms`) from its own contrastively-aligned encoder — so you must run the encoder too, not just the generator. This makes `formula_crane.py` a prerequisite, not an optional nicety. |

## Verdict: **NO-GO** (as of 2026-11-29), for one decisive reason

The code is MIT and clean, there is no compiled extension to fight, and the
compute fits a Kaggle session. But **there is nothing to run**: the weights,
the pretrained encoder and the `MS2FORGE_ASSETS` bundle that every script
indexes (`${MS2FORGE_ASSETS}/...`) are all part of the withdrawn download, and
they are not in the repo. What remains is a training recipe (500 pretrain
epochs on FragHub + 500 k MS2Mol iterations, 8 GPUs) — strictly out of scope
for a 9 h notebook, and it also needs the FragHub pretraining parquet.

Secondary, non-fatal frictions if the weights come back: cp39-only wheels
against a cp3.10/3.11 Kaggle image; vendoring ~2.3 GB of torch+wheelhouse into a
private dataset; unreported GPU memory; and a licence that covers the code but
silently excludes the weights.

### What to do instead (same mechanism, weights actually exist)

1. **FRIGID** (Zenodo `19685145`) — formula-conditioned, public weights,
   MSG top-1 11.9 % base / 18.3 % reported, NPLIB1 15.0 %. Lowest
   integration risk of the group.
2. **MS-BART** (`OpenDFM/MS-BART`, MIT, weights on Figshare `30393544`) — most
   relevant asset in the whole survey, because it is also a
   **fingerprint → structure decoder** and scores **47.6 % top-1 from a gold
   4,096-bit fingerprint** vs 1.1 % from a predicted one. The notebook already
   computes a 10,226-bit FPNet vector per molecule; that gap is the size of the
   prize if a decoder is wired to our own bits.
3. Re-check `huaqiyao/MS2forge` in ~2–4 weeks. If the Drive link returns, the
   verdict flips to GO with the 5-step plan in the main report unchanged, and
   the formula crane is already validated (78 % recall at 3 ppm).

Sources: repo `README.md`, `LICENSE`, `environment.yml`, `configs/sample.yml`,
`configs/encoder.yml`, `models/gnn.py` (raw files on `main`); JACS Au article
and Supporting Information (Tables S5, S9, S15, Notes S3/S9); Kaggle
`docker-python` image metadata.
