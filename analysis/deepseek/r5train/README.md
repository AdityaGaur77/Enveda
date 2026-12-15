# CASMI 2026 Scorers — Original Training Code, Data Prep & Configs

This dataset provides the self-contained data preparation scripts, model kits, original training scripts, and exact checkpoint metadata/configs (`checkpoint_configs.json`) used to train the five published CASMI 2026 scorer checkpoint datasets:

| Model | Published Kaggle Checkpoint Dataset | Training Script(s) | Model Kit(s) | Params |
|---|---|---|---|---|
| **V7 XInst** (`V7-G_XINST` & `V7-X_XINST`) | [`jnliang/casmi26-scorer-v7-xinst`](https://www.kaggle.com/datasets/jnliang/casmi26-scorer-v7-xinst) | `train_v7_g_xinst.py`, `train_v7_x_xinst.py` | `v7_xinst_kit.py`, `v6_phys_kit.py`, `v6_xphys_kit.py` | 8.34M (`G`), 5.29M (`X`) |
| **V7 CrossPhys** (`V7CrossPhysHead`) | [`jnliang/casmi26-scorer-v7-crossphys`](https://www.kaggle.com/datasets/jnliang/casmi26-scorer-v7-crossphys) | `train_v7_crossphys.py` | `v7_crossphys_kit.py`, `magma_v2_kit.py` | 0.65M (on frozen `V7-G_XINST`) |
| **V9 FwdFrag** (`V9TimsFwdFrag`) | [`jnliang/casmi26-scorer-v9-fwdfrag`](https://www.kaggle.com/datasets/jnliang/casmi26-scorer-v9-fwdfrag) | `train_v9_fwdfrag.py` | `v9_fwdfrag_kit.py`, `magma_v2_kit.py` | 11.52M |
| **V10 FwdFrag** (`V10TimsFwdFragGPS`) | [`jnliang/casmi26-scorer-v10-fwdfrag`](https://www.kaggle.com/datasets/jnliang/casmi26-scorer-v10-fwdfrag) | `train_v10_fwdfrag.py` | `v10_fwdfrag_kit.py`, `magma_v2_kit.py` | 21.30M |
| **V11 IsomerCross** (`V11MultiSpecIsomerCrossPhys`) | [`jnliang/casmi26-scorer-v11-isomercross`](https://www.kaggle.com/datasets/jnliang/casmi26-scorer-v11-isomercross) | `train_v11_isomer_crossphys.py` | `v11_isomer_crossphys_kit.py`, `v10_fwdfrag_kit.py`, `magma_v2_kit.py` | 12.34M |

All transitive Python dependencies (`train_v4_timsclean.py`, `train_v45_timsclean.py`, `train_v5_puretims.py`, `train_v6_gphys.py`, `train_v6_xphys.py`, `scorer_v2_kit.py`, `spec2graph_kit.py`, `v4_timsclean_kit.py`) are included in the root directory so every script runs out of the box.

---

## 1. Datasets & Exact Usage Boundaries

1. **Primary MS/MS spectral training data (ALL 5 models):**
   - Exclusively the official competition **`train.parquet`** (no external MS/MS spectral libraries, no test data).
   - Preprocessing (`prep_scorer_v2_data.py`): finite `precursor_mz > 0`, >= 3 valid positive peaks (`mz > 0`, `intensity > 0`), capped to top-96 peaks by intensity, base-peak normalized → **2,440,569 spectra** across **275,810 unique `inchikey14` molecules** (after per-molecule spectrum deduplication in V7 XInst / V7 CrossPhys: **2,137,049 spectra / 275,445 molecules**; in V11 with >= 2 peaks: **2,440,560 spectra**).
   - Natural-product tagging (`is_np`): `ingest_lib` in `{riken, gnps, massbank, mona, msdial, enveda-np-examples, masaryk, spectraverse}` (or `src >= 2` in `pool_meta.parquet`).

2. **Auxiliary public candidate-structure pool (`pool_meta.parquet`):**
   - Source: `casmi26-v2-pool/pool_meta.parquet` from [`dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets) (version 9; 710,701 train + COCONUT structures), merged with any extra `train.parquet` `inchikey14`s into a 715,048-molecule table (`mol_meta.parquet`).
   - **V7 XInst, V9 FwdFrag, V10 FwdFrag, V11 IsomerCross:** Non-train structures from `pool_meta.parquet` were **never used during training** (neither as positives nor as negatives; strict `in_train == 1` only). They were used **only as candidate decoys** for local validation (`val1000` and `TimNP-CV-500`).
   - **V7 CrossPhys:** Positive queries and all MS/MS spectra come strictly from `train.parquet`. Top-16 hard-negative structural isomers (by frozen `V7-G_XINST` cosine similarity, same-formula / ±15 ppm fallback) were mined from the unified 715k `train.parquet + pool_meta.parquet` structure set (SMILES only, no external spectra).

3. **Auxiliary public split/SMILES reference (V7 XInst & `val1000` only):**
   - `spectrum_split_manifest.parquet` and `molecules.parquet` from [`popwenman/casmi26-scorer-train-v80`](https://www.kaggle.com/code/popwenman/casmi26-scorer-train-v80) were used to align the `val1000` validation split keys (`prep_scorer_v2_data.py`) and optionally reuse pre-canonicalized train SMILES for tautomer-canonical RDKit Morgan R2 fingerprints (`prep_v4_taut_fp.py`).

---

## 2. Two-Stage Split Protocol (`best_validation` vs `final`)

Every published checkpoint dataset contains two checkpoints per model:

- **Stage 1 — Murcko-Scaffold-Disjoint CV (`best_validation_*.pt` / `*_best`):**
  - **`TimNP-CV-500`** (`build_timnp_cv500.py`, seed `20261130`): 500 real Enveda `timsTOF` natural-product molecules (`206 enveda-np-examples` + `294 enveda-180` NPs; 457 unique Murcko scaffolds; 3,019 `timsTOF` spectra), evaluated against 256 hard same-formula / ±10 ppm decoys (and cached Top-25 hard candidates from CV `V7-G_XINST` for CrossPhys / V9 / V10 / V11).
  - **`val1000`** (`prep_scorer_v2_data.py`, seed `20261125`): 1,000 Murcko-scaffold-held-out NP molecules aligned with the `v80` validation split (excluding `enveda-np-examples`).
  - All training molecules sharing any Murcko scaffold with `TimNP-CV-500` or `val1000` are quarantined out of CV training → **268,092 CV-train molecules** (**267,755** after dedup in V7).
- **Stage 2 — 100% Full-Data Refit (`final_*.pt` / `*_final`):**
  - After passing the Stage 1 CV go-gate, the model is trained from scratch on **100% of competition `train.parquet`** (**275,810 molecules**; **275,445** after dedup in V7) using a separate random seed.

*(Downstream notebooks such as `e160` and its derivatives load `v7_g_xinst_final`, `final_crossphys.pt`, `final_v9_fwdfrag.pt`, and 2-seed ensembles of `best_validation + final` for `V10` and `V11`.)*

---

## 3. End-to-End Reproduction Commands

### Step 0: Data Preparation (CPU, once)

```bash
# 1. Build unified mol_meta.parquet, spec_meta.npz, CSR peaks, and val1000 split
python3 prep_scorer_v2_data.py \
  --train /path/to/train.parquet \
  --pool /path/to/casmi26-v2-pool/pool_meta.parquet \
  --v80-manifest /path/to/v80/spectrum_split_manifest.parquet \
  --out ./scorer_v2_next_data

# 2. Extract 2D molecular graphs (mol_graphs_715k.npz)
python3 prep_mol_graphs.py --data ./scorer_v2_next_data

# 3. Compute 2048-bit tautomer-canonical Morgan R2 FPs (used by V7 XInst)
python3 prep_v4_taut_fp.py \
  --data ./scorer_v2_next_data \
  --v80-mols /path/to/v80/molecules.parquet

# 4. Build spec_is_tims.npy, spec_is_enp.npy, and TimNP-CV-500 zero-leakage split
python3 build_timnp_cv500.py \
  --data ./scorer_v2_next_data \
  --train /path/to/train.parquet \
  --eval-out ./eval_cache/timnp_cv500
```

### Step 1: V7 XInst (`jnliang/casmi26-scorer-v7-xinst`)

```bash
# V7-G_XINST (8.34M; CV best ep 21 seed=20261171 -> Full refit ep 24 seed=20261878)
python3 train_v7_g_xinst.py \
  --data ./scorer_v2_next_data \
  --out ./out_v7g \
  --mode ab_then_refit \
  --ctrl-epochs 24 --v7-epochs 34 --refit-epochs 38 \
  --steps-per-epoch 650 --batch-size 128 --hard-negatives 16

# V7-X_XINST (5.29M; CV best ep 52 seed=20261172 -> Full refit ep 58 seed=20261879)
python3 train_v7_x_xinst.py \
  --data ./scorer_v2_next_data \
  --out ./out_v7x \
  --epochs 64 --steps-per-epoch 650 --batch-size 128 --hard-negatives 16
```

Build the Top-25 hard-candidate cache for Stage 1 CV evaluation of V7 CrossPhys / V9 / V10 / V11:

```bash
python3 build_cv_v7g_top25_cache.py \
  --data ./scorer_v2_next_data \
  --ckpt ./out_v7g/v7_g_xinst/best_validation_model.pt \
  --out ./cv_v7g_top25_cache.npz
```

### Step 2: V7 CrossPhys (`jnliang/casmi26-scorer-v7-crossphys`)

```bash
# CV ep 12 (seed=20261201, frozen best_validation_model.pt) -> Full refit ep 14 (seed=20261202, frozen final_model.pt)
python3 train_v7_crossphys.py \
  --data ./scorer_v2_next_data \
  --v7g_dir ./out_v7g/v7_g_xinst \
  --val_cache ./cv_v7g_top25_cache.npz \
  --out ./out_v7cp \
  --epochs 12 --eval_every 2 --batch_size 16 --k_cands 8 \
  --mine_topk 16 --max_peaks_cross 48 --max_train_np 24000 --max_train_syn 6000 \
  --d_cross 128 --ppm_sigma 7.0 --lr 3e-4
```

### Step 3: V9 FwdFrag (`jnliang/casmi26-scorer-v9-fwdfrag`)

```bash
# CV best ep 18 / 20 (seed=20271201) -> Full refit ep 20 (seed=20271202)
python3 train_v9_fwdfrag.py \
  --data_dir ./scorer_v2_next_data \
  --top25_cache ./cv_v7g_top25_cache.npz \
  --out_dir ./out_v9 \
  --cv_epochs 20 --full_epochs 20 \
  --epoch_samples 104000 --batch_size 128 --lr 4e-4
```

### Step 4: V10 FwdFrag (`jnliang/casmi26-scorer-v10-fwdfrag`)

```bash
# CV best ep 20 / 22 (seed=20261202) -> Full refit ep 22 (seed=20261299)
python3 train_v10_fwdfrag.py \
  --data_dir ./scorer_v2_next_data \
  --top25_cache ./cv_v7g_top25_cache.npz \
  --out_dir ./out_v10 \
  --cv_epochs 22 --full_epochs 22 \
  --epoch_samples 104000 --batch_size 192 --lr 4.2e-4
```
*(Optional: pass `--v9_cv_scores` to log live zero-leakage `V9_CV + V10_CV` ensemble metrics during CV.)*

### Step 5: V11 IsomerCross (`jnliang/casmi26-scorer-v11-isomercross`)

```bash
# Stage 1 CV: ep 18 (seed=20261203)
python3 train_v11_isomer_crossphys.py \
  --data_dir ./scorer_v2_next_data \
  --top25_cache ./cv_v7g_top25_cache.npz \
  --out_dir ./out_v11 \
  --cv_epochs 18 --full_epochs 18 \
  --epoch_anchors 72000 --batch_size 24 --k_slate 6 --lr 3.2e-4

# Stage 2 Full Refit: ep 18 (seed=20261293)
# (Note: CV achieved standalone 0.75020 and boosted V9+V10 at w=0.08 to 0.83494;
# the fixed 0.25-weight go-gate in the script returned FAIL, so Stage 2 was launched with --skip_cv.)
python3 train_v11_isomer_crossphys.py \
  --data_dir ./scorer_v2_next_data \
  --top25_cache ./cv_v7g_top25_cache.npz \
  --out_dir ./out_v11 \
  --skip_cv --full_epochs 18 \
  --epoch_anchors 72000 --batch_size 24 --k_slate 6 --lr 3.2e-4
```

---

## 4. Machine-Readable Checkpoint Provenance

See `checkpoint_configs.json` in this dataset for the exact `sha256`, byte size, parameter count, epoch, stage, validation metrics, and full `cfg` dictionary extracted directly from all 12 published `.pt` checkpoints.

## License

`CC0-1.0` (consistent with all five published checkpoint datasets; competition data usage remains subject to the Enveda CASMI 2026 competition rules).
