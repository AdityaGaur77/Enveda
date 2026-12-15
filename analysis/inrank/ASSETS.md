# ASSETS — what is actually in each downloaded bundle

Scope: the five bundles under `%LOCALAPPDATA%\Temp\opencode\ds_*` plus the local panel benchmark.
Everything below was read out of the code and the checkpoint tensors, not inferred from dataset cards.
Nothing in any bundle contains NIST spectra or NIST-derived weights; one comment inside
`ds_code/casmi/chem.py` says "Monoisotopic masses of elements (NIST)", which is a periodic-table
constant table, not the NIST library — no action needed.

Legend for "GPU": *inference* is CPU-viable for every checkpoint here (they are 5–70 MB); the GPU
column says what **training** needs.

---

## 1. `ds_timstof/` — srinath2495 timsTOF spectrum↔structure scorer

| | |
|---|---|
| Files | `model.py`, `model_architecture.py` (full trainer, 481 lines), `features.py`, `config.json`, `config_used.json`, `input_paths.json`, `split_audit.json`, `compliance_report.json`, `training_result.json`, `model.pt` / `best_model.pt` / `final_model.pt` (20.09 / 20.09 / 20.09 MB) |
| Architecture | Dual encoder. **Spectrum tower**: per-peak 44-d input = 4 raw features (`mz/1000`, `sqrt(I)`, `log1p(100I)/log101`, `(precursor−mz)/1000`) + sin/cos of (m/z, neutral loss) × 10 octave frequencies `2^k·π`; `Linear(44→256)`; a CLS token = learned vector + `MLP(4→256)` metadata + `Embedding(17→256)` adduct; 4 × `TransformerEncoderLayer(d=256, h=8, ff=1024, pre-norm, dropout .1)`; `LayerNorm`; then two heads: `spec_projection 256→256` (L2-normed) and `fp_head 256→2048`. **Molecule tower**: `log1p(FP)` → `Linear(2048→512)` → `LayerNorm` → `GELU` → `Dropout` → `Linear(512→256)`, L2-normed. |
| Input / output shapes | Spectrum `(B, 96, 4)` + `lengths (B,)` + `meta (B,4)` + `adduct (B,)` → embedding `(B,256)` and FP logits `(B,2048)`. Molecule `(B,2048)` Morgan counts → `(B,256)`. |
| Loss | Symmetric InfoNCE at T=0.08 (hard negatives appended to the denominator, not just in the batch) + 0.5 × BCE on binarised Morgan-2048. |
| Weights present | **Yes**, three near-identical files. `final_model.pt` == `best_model.pt` (same size); `model.pt` is the last step. All load into the class in `model.py` with no key mismatch (verified: 71 tensors, all shapes match `dp fp_bits=2048 width=256 layers=4`). |
| Reported accuracy | `val_mrr25 = 0.4144`, `val_r1 = 0.2375` over 400 identity-disjoint (fold 0) queries; pool = same-formula ∪ ±15 ppm. 15 epochs, `steps_per_epoch=400`, `bs=128` → 6,000 steps, 2.54 M training spectra, **507.8 s on 2×T4**. |
| Licence | **None declared.** No `LICENSE`, no dataset card in the bundle. |
| GPU | Inference: no. Training as published: no (8.5 min on 2×T4); from scratch on 1×T4 ≈ 20 min. |
| **Blocker** | Positives are drawn from *all* libraries including `enveda-180` (only down-weighted 0.35×, `model_architecture.py:370-376`). `enveda-180` is exactly where the 400 test spectra live, carrying the same-formula decoy label. **This checkpoint has memorised the wrong target for the test rows.** Use it only as an architecture + loader reference, or as a starting point for a repair run with both contaminated libraries removed. |

## 2. `ds_nas/` — develuse FPNet NAS (the 0.573 source)

| | |
|---|---|
| Files | `fpnet_tf.pt` (30.6 MB), `fpnet_mlp.pt` (66.9 MB), `fpnet_cnn.pt` (18.1 MB), `val_probs_{tf,mlp,cnn}.pt`, `fpnet_config.json`, `fpnet_report.json` (676 lines), `nas_report.json` (828 lines, 27 trials), `colab_receipt.json`, `fpnet_excluded_identities.json`, `worker.log` (**0 bytes**) |
| Input screen | Three encodings of the same MS2: (a) **mlp** input `(B,2017)` = 1500 binned fragments + 500 binned neutral losses + 17 metadata; (b) **tf** `(B,64,68)` peaks (`m < precursor−0.5`, top 64 by intensity, `sqrt(I/max)`) with 68 = 4 raw + 2 scalars × 16 sinusoidal frequencies × (sin,cos); (c) **cnn** 0.1 Da binned spectrum, 2→64 channels |
| Architecture | mlp `2017→2048→2048→4096` (16.7 M params, dropout .2); tf `d=256, 4 layers, 8 heads, nfreq 16, fmax 2.5` → `LayerNorm→1024→GELU→4096` (7.6 M); cnn 8 conv blocks (k=5) → flatten 128 + 17 meta → `1024→4096` (4.5 M) |
| Output | `(B,4096)` Morgan r2 (chirality off) probability vector. Ranking score = plain dot product with the candidate Morgan. |
| Weights present | **Yes, all three.** But **no training or inference code**: only weights + JSON reports. Re-instantiating them means guessing the exact 17 metadata dims and the 68-d peak vector layout. |
| Validation | `val_rule = sha256(inchikey14+"fpval") % 100 < 3`, identity-disjoint; `excluded_identity_libraries = ["enveda-np-examples","enveda-180"]` → **already clean of the decoy trap**. |
| Reported accuracy | identity-disjoint *isomer* MRR@25 / top-1: **tf 0.5729 / 0.4279** (unknown group 0.5536 / 0.4182, known-analogue 0.6020 / 0.4426), mlp 0.5168 / 0.3766, cnn 0.2539 / 0.1045, 3-model ensemble 0.5666 / 0.4232. Total wall clock 19,837 s ≈ 5.5 h on one T4. |
| Licence | **None declared.** |
| GPU | Inference: no. Training: yes (5.5 h T4 for the whole NAS + 3 finals). |
| **Caveat** | `fpnet_excluded_identities.json` is the empty list `[]` — the exclusion is enforced by *library name* in config, not by an explicit key list, so an auditor cannot see which identities were removed. `worker.log` is empty, so there is no provenance trace for the "0.573" number beyond the self-reported JSON. |

## 3. `ds_code/` — ahmedberatozer CASMI26 training code (the reproducible recipe)

| | |
|---|---|
| Files | `casmi/` (16 modules: `fpnet.py`, `traindata.py`, `chem.py`, `spectra.py`, `pool.py`, `xenc.py`, `engine.py`, …), `scripts/01…10` + `06_train_fpnet.py` + 7 `exp_*.py`, `dreams_ft/` (DreaMS fine-tune), `fe_v4/` (feature + LightGBM ranker builders), `class3_v2/` (class-3 priors), `fpnet_v2/`, `engine_v6_casmi/`, `v1fe_code_casmi/`, `logs/` (15 training logs), `LICENSE` (MIT), `THIRD_PARTY_NOTICES.txt`, `README.md` (302 lines, per-artefact SHA256 + exact commands) |
| Architecture (`casmi/fpnet.py`) | 160-peak multi-scale sinusoidal m/z + neutral-loss embedding (`10^[-2,3.3]`), intensity `Linear(2→d)`, a global token from precursor + CE + `ce_known` + `merged` + `mode` + `log1p(precursor)` plus adduct embedding, 8 pre-norm attention blocks (`F.scaled_dot_product_attention`), `d=512, h=8`; head = `concat(CLS, mean-of-peaks)` → `Linear(1024→2048)` → `GELU` → `Linear(2048→nbits)`; separate element head → 10 log-counts. |
| Loss | `BCE(fp)` + 1.0 × `CE` over the true structure plus **K=63 negatives sampled from the ±10 ppm mass window** + 0.1 × `MSE(log1p element counts)`. |
| Training | 40,000 steps, bs 256, AdamW 3e-4 / wd 0.05 / betas (.9,.98), 2k warm-up + cosine to 2 %, bf16, EMA 0.999, spectrum-merge augmentation p=0.5, holdout folds `np, nplib, syn, plusk, twin`. |
| Weights present | **No.** This bundle is code + logs only; the three published checkpoints live in Kaggle datasets (`casmi26-v3-models`, `casmi26-v4b-models`, `casmi26-fpnet-full1`) that were not downloaded. |
| Reported accuracy (from `ext/…/results_fingerprint_seen_unseen.json`, produced with these checkpoints) | panel, nospec pool window, 499 queries: **MRR@25 0.581 (FPNet A) / 0.589 (A+B), top-1 0.421 / 0.429, top-25 0.952 / 0.956**. Training structures: 0.934 / 0.941. `full1` (panel in training) 0.928 — i.e. the gap between 0.43 and 0.89 is pure recall. |
| Licence | **MIT**, with a documented DreaMS sub-notice (MIT code, CC BY 4.0 SSL checkpoint). Cleanest provenance of the five. |
| GPU | Yes for training (reference logs imply 2–8 h on a T4); reading the code: no. |

## 4. `ds_sota/` — `spec2fp_model.pt` + `candidate_index_e180x.parquet`

| | |
|---|---|
| Files | `spec2fp_model.pt` (10.2 MB), `candidate_index_e180x.parquet` (581,244 rows) |
| Architecture | `Linear(1500→768)` → BatchNorm → (ReLU) → `Linear(768→768)` → BatchNorm → (ReLU) → `Linear(768→1024)`. 1500 = a binned MS2 vector whose binning is **undocumented**; 1024 = output; no sigmoid, no head index beyond `net.8`. |
| Index | `smiles`, `exact_mass`, `ik14`, `is_np`, `on_bits` (sparse list of on-bit indices for the 1024-bit space). |
| Weights present | Yes, but loadable only if the 1500-bin convention is guessed. |
| **Provenance** | **UNCLEAR — flag.** No README, no dataset card, no licence, no training code, no log, no validation number. The bundle cannot be audited, so under the host's reproducibility rule its weights are unusable. The `candidate_index` is also tied to an unknown fingerprint scheme. |
| GPU | No. |
| Verdict | **Excluded from the plan.** Kept only as a record that a 581 k mass-indexed candidate table in this shape exists. |

## 5. `ds_lotus/` — LOTUS natural-product structure table

| | |
|---|---|
| Files | `natural_products.parquet` (149,983 rows: `ik14`, `scorer_key`, `smiles`), `build_receipt.json`, `README.md` |
| Provenance | `qwertykeypadapple/casmi26-lotus-candidates`, **CC0-1.0**, LOTUS frozen release 2026-04-13, Zenodo record 19360665. `scorer_key` recomputed with the competition RDKit 2026.03.3 wheel; parity spot-checked against an older mixed table (149,978 rows compared, 199 rows rescored). No labels, no spectra, no NPAtlas rows. |
| Use | Candidate pool / negative pool for `dbdrop`. 196 of the 250 panel molecules are present (by raw InChIKey14). |
| GPU | No. |

## 6. Local, already in the repo — the panel benchmark (`ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/`)

| | |
|---|---|
| Files | `panel.parquet` (250 molecules), `pubchem_candidates.parquet` (1,939,476 rows, 246 molecules), `main_candidates.parquet` (89,418 rows × 3 scenarios), `results_*.json` × 4, `np_tables.py` / `main_tables.py` / `np_eval.py` / `main_eval.py` / `merge_eval.py` / `fpnet_window_eval.py` |
| Contents | per-candidate FPNet A+B scores, connectivity/scorer keys, truth flag, pool membership, PubChem documentation counts. **No SMILES and no spectra** — so a *new* model cannot be scored on this table directly; it can only be compared through the pool-window protocol (`fpnet_window_eval.py`). |
| Numbers used as the incumbent bar | nospec pool window: MRR@25 0.581 / 0.589 (A / A+B), top-1 0.421 / 0.429, top-25 0.95. Merged dbdrop rule: **MRR@25 0.718**. |
| GPU | No — seconds to replay. |

---

## Findings table

| Asset | Weights | Code | Clean of the enveda-180 decoy trap | Licence | GPU for training | Usable now |
|---|---|---|---|---|---|---|
| `ds_timstof` (srinath2495) | yes (3 ckpt) | **full trainer + features** | **NO** — trains on `enveda-180` positives | undeclared | 20 min / T4 | as architecture + loader only |
| `ds_nas` (develuse) | yes (tf/mlp/cnn) | **NONE** | yes (both libraries excluded) | undeclared | 5.5 h / T4 (done) | weights only; loader must be reverse-engineered |
| `ds_code` (ahmedberatozer) | **no** | full, MIT, audited | yes (holdout folds) | MIT | 2–8 h / T4 | as the recipe + harness |
| `ds_sota` | yes | none | unknown | **unknown** | unknown | **no — provenance unclear** |
| `ds_lotus` | n/a (table) | build receipt | n/a | CC0-1.0 | none | yes, as a candidate pool |

**Consequences for the plan**

1. The only bundle with *both* a runnable trainer and a loadable checkpoint is `ds_timstof`, and it is
   the one contaminated by the decoy labels. It is therefore a **starting harness**, not a model to use.
2. The only bundle that already avoids the decoy trap *and* reports a panel-shaped number is `ds_nas`
   (0.573 isomer MRR), but its loader is missing — 2–4 h of reverse-engineering with only one
   number to validate against.
3. `ds_code` supplies exactly what the plan needs: `chem.score_key`, `neutral_mass`, `traindata`
   negative sampling, the 40 k-step recipe and the reference numbers to beat.
