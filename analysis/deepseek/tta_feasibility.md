# Test-time adaptation of the spectrum scorer: feasibility and prototype

**Notebook inspected:** `kaggle/a511-nist/casmi26-a511-nist.ipynb` (zero-based cell indices below).  
**Verdict:** **GO for a small, guarded engineering experiment; not evidence for a submission yet.** The appropriate target is the **popwenman v80 `SpectrumCandidateModel`**. It is small, warm-startable, already supplies half of the main neural ensemble, and has complete local code and checkpoints. A three-epoch adaptation is cheap; rebuilding features and rescoring the full lists dominate runtime. The clean offline check found **no adapted-vs-unadapted rank-1 change**.

## 1. Which neural scorers affect rank 1?

### Main final-list scorer: public v1 + popwenman v80

| Component | Location and checkpoint | How it affects ordering |
|---|---|---|
| Public `sanpier/casmi-spectrum-model-v1` | Cells 12–13 and 15; `PUB_BUNDLE/final_model.pt`. Local matching asset: `ext/sanpier__casmi-spectrum-model-v1/final_model.pt`, SHA-256 `44436b2daec64373e66f9120dd2389c24fc83dd9430ebeeac18e3cb49dcb9642`. | Cell 13 `score_final_lists()` runs `neural_scores.py` over the frozen final 25 on CUDA. Its output is required by cell 15. |
| **Popwenman v80** | Cell 15 `_seed_folders()` / `_swap_to_ours()` stages `/kaggle/working/ours_bundle/final_model.pt`. Attached kernel source: `popwenman/casmi26-scorer-train-v80`. Local identical checkpoint: `kaggle/p487_out/ours_bundle/final_model.pt` and `branch_p540/popwenman_v80/casmi_spectrum_model_ours_v80/final_model.pt`, SHA-256 `c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46`. | Scores the same lists. Cell 15 lines 72–80 forms `0.5*z(public) + 0.5*z(v80)` within each molecule. |

The ensemble enters the order in two places:

1. Cell 12's embedded `consensus.py::leader_safe_order`, called through cell 13 `build_consensus()` and cell 15: with baseline rank `b`, neural rank `n`, and offset 3, rank 1 uses `1/(3+b) + 0.25/(3+n)`; ranks 2–25 use weight 0.75 in the selected `CUSTOM` variant (cell 3).
2. Cell 20 `pxm_merge()` reuses neural rank with documentation, NP, and mass terms. Physical/fragment, mass, ExtLib, network, APRIOR, UNIQ, NPX/E180X, and finally VT can subsequently overwrite the order. Thus the dual-neural score is important but is **not** the sole final rank-1 determinant.

**Why v80 is the best adaptation target:** it has the stronger recorded holdout diagnostic (MRR@25 **0.6602795**, epoch 52, versus public v1's 0.4844074), contributes half of the main ensemble, and has a complete recovered training history and both holdout and full-refit checkpoints. It is also much simpler to adapt than the larger FPNet/forward-simulator stack.

### VT `NEURAL`: related architecture, different role

Cell 53 lines 7–8 configures:

- `bgunshui/casmi26-scorer-v2-model/**/final_model.pt`, weight **0.125**;
- `ishankarnick/casmi-scorer-x1full/**/final_model.pt`, weight **0.375**.

`ref_notebooks/dec_vt_runner.py:182–213` loads the same configurable `SpectrumCandidateModel` and scores up to 64 spectra and 40 candidates. `ref_notebooks/dec_vt_core.py:248–264` reorders those 40 by `s + 0.125*z(v2) + 0.375*z(x1full)`. Crucially, `merge()` still compares each virtual candidate's original `s`: the neural term changes which VT candidate is considered first and the fill order, not the insertion margin itself.

The local v2 weights are byte-identical to v80, but no local `x1full` checkpoint was found. VT adaptation would therefore have fewer verifiable assets and a more indirect final-order effect. It is not the smallest first experiment.

### Other neural paths

- FPNet A/B/fold0/full1 influence Engine 1, PubChem promotion, UNIQ, and VT. Local FPNet A/B have about **49.69M parameters each**, so they are not the smallest TTA target.
- FRNet (`taeyangg4/casmi26-fr3to25-clean/fr_model.pt`, cell 31) is active only on ranks 3–25; ranks 1–2 are locked at its stage.
- GLACIER/ICEBERG are candidate-to-spectrum forward models followed by spectral similarity, not the same spectrum-to-candidate scorer. Their previous fine-tuning/reranking failures also make them a poor first TTA surface.

## 2. Can v80 be fine-tuned inside the notebook?

### Model and input surface

The shared implementation is `SpectrumCandidateModel` in `ext/sanpier__casmi-spectrum-model-v1/model.py` (identical architecture in `ref_notebooks/dec_vt_kit_model.py`):

- **2,963,840 trainable parameters**, about **11.3 MiB** of FP32 weights; the checkpoint is about 11.87 MB.
- Spectrum input: up to 96 peaks, four channels per peak: `mz/1000`, square-root normalized intensity, `log1p(100*intensity)/log(101)`, and neutral loss `(precursor-mz)/1000`. Metadata are precursor/1000, mean collision energy/100, CE-known, and polarity; there are ten named adduct embeddings plus unknown.
- `model.py` adds sine/cosine encodings to m/z and neutral loss, giving 44 peak features. Three pre-norm Transformer layers use width 192, six heads, and feed-forward width 768.
- Candidate input: stereo-stripped, tautomer-canonicalized RDKit radius-2 Morgan fingerprint, **2,048 bits**, followed by a `2048 -> 512 -> 192` MLP.
- For each spectrum/candidate pair, the score is cosine/0.1 plus `2 * predicted_fingerprint_dot / 2048`; the main inference helper averages this raw score over all usable spectra.

No model object survives to an appended cell: main and VT scorers run in subprocesses. The prototype therefore reloads `OURS_BUNDLE/final_model.pt`. The original tensors are not persisted either; peaks and candidate fingerprints must be rebuilt with `features.py`.

### Training code and checkpoint state

The public dataset contains the full pipeline:

- `ext/sanpier__casmi-spectrum-model-v1/prepare.py`, `train.py`, `features.py`, `model.py`, `inference.py`;
- `ref_notebooks/bgunshui_scorer-train-public/casmi26-scorer-train-public.py` shows the longer v80 schedule;
- `branch_p540/popwenman_v80/kit_staged/` and `.../casmi_spectrum_model_ours_v80/` contain the recovered code, weights, and histories.

`train.py` implements AdamW, AMP, gradient clipping, retrieval cross-entropy, and auxiliary fingerprint BCE. It cannot be invoked unchanged for this TTA: it constructs a fresh model, expects a prepared binary cache, and samples global hard negatives rather than the exact current 25-candidate lists. Checkpoints contain `state_dict`, `epoch`, and `stage`, **not optimizer/RNG state**. A small custom warm-start listwise loop is therefore required and is implemented in `kaggle/p500/tta_cell.py`.

### Proposed smallest training configuration

- Freeze the candidate tower and all but the last spectrum Transformer block.
- Train the last block, final spectrum LayerNorm, spectrum projection, and fingerprint head: **877,568 parameters**.
- One listwise softmax over the actual candidates per pseudo-labelled molecule, target = the frozen pipeline's original rank-1 structure, plus a weak (`0.10`) fingerprint BCE term.
- Three epochs, learning rate `1e-5`, weight decay `1e-4`, gradient clipping 1.0, deterministic seed, no rest-set early stopping.
- Rescore non-confident current lists and rerank only their first five with `-log(incumbent_rank) + 0.35*z(adapted_score)`. Candidate identities and the tail stay fixed; library-sure lists are protected.

### GPU memory and time estimate

For the whole model, FP32 weights are about 11.3 MiB. Only 0.878M parameters receive gradients and AdamW state, so model/optimizer memory is tens of MiB; CUDA context and activations dominate. One molecule at a time (at most 64 spectra and 25 candidates) should remain **comfortably below 2 GiB** on a 16 GB T4. This is an estimate, not a measured peak.

Measured references:

- v80 full training on a T4 recorded about **16.4 s for 500 steps** at its best epoch (`branch_p540/popwenman_v80/casmi26-scorer-train-v80.log:7135`). The proposed 180–300 small steps should take tens of seconds, not hours.
- A related 12-molecule smoke run scored the final lists in about **10 s per model** (`work/out_nn480_v1/casmi26-nn480.log:40–48`). Linear scaling to hundreds of molecules is only an order-of-magnitude guide, but shows that full-list rescoring, not the three epochs, dominates.
- Repeated local CPU clean checks (5 pseudo-labels, 13 evaluation molecules, both unadapted and adapted scoring) took **16–35 s**. Applied safety fixtures (8 pseudo-labels, 2 rescored molecules) took **6–11 s** on CPU.

**Estimate for 60–100 pseudo-labelled molecules, three epochs, and a full 400-molecule rescoring pass on a T4: about 5–10 minutes end-to-end.** Training alone should be under a minute; RDKit feature construction and inference account for most of the range. The cell has a **900 s hard cap** and skips when the session margin is inadequate.

## 3. `/kaggle/working` artifacts available at the end

| File | TTA use |
|---|---|
| `submission.csv` | Current lists after every overlay, including VT; this is what the appended cell rescoring must read. |
| `submission_before_vt.csv` | Lists immediately before VT. |
| `frozen_candidate_evidence.parquet` | Original final-25 rows with `molecule_id`, `smiles`, `metric_key`, `baseline_rank`, `processed`, `library_max`, other engine ranks, ICE/GLACIER evidence. Supplies `library_max` and the certified original leader. |
| `effective_query_spectra.parquet` | Actual grouped query spectra: peaks, intensities, precursor, adduct, mode, collision energy, instrument. Join by `molecule_id`. |
| `neural_public.parquet`, `neural_ours.parquet` | Separate public-v1 and v80 scores before their ensemble. Useful identity controls. |
| `neural_candidate_features.parquet` | Combined dual-neural features and all frozen evidence columns. |
| `outsider_evidence.parquet`, `outsider_neural_features.parquet`, `outsider_public.parquet`, `outsider_ours.parquet` | Additional candidates and separate scores when outsider collection succeeds. |
| `ours_bundle/` | v80 `final_model.pt`, `config_used.json`, public `config.json`, `model.py`, `features.py`. |
| `vt_lists.json` | Virtual candidates, keys, FPNet/prior scores, tower information, and combined VT order; not raw query spectra or separate raw neural arrays. |
| `e004_candidate_inputs.json`, `variants/submission_*.csv`, `submission_baseline0465.csv` | Earlier candidate channels and list controls. |
| `submission_pipeline.log`, `submission_neural.log`, other `*.log` | Actual stage output and timings when a run is available. |

No persistent peak/fingerprint tensor cache is written; the appended cell must rebuild these inputs.

## 4. Risks and the nine-hour budget

1. **Pseudo-label noise and popularity bias.** On the full panel, `library_max >= 0.9` selects 64/250 molecules. The published `z(ranker)+0.15*popularity` rule's leader is correct for **62/64** (96.9%), not 100%. Confident hits are systematically easier and better documented than the rest, so adaptation can move the model toward the wrong chemistry.
2. **Leader provenance.** `library_max` belongs to the frozen pipeline's original leader; a later VT/virtual leader is not certified by that match. The prototype uses `baseline_rank == 1` from `frozen_candidate_evidence.parquet`, skips it if absent from the current list, and never treats a VT replacement as the pseudo-label merely because it is current rank 1.
3. **Overfitting/catastrophic forgetting.** Even the reduced 0.878M trainable surface is large relative to 60–100 groups. The molecule tower is frozen, LR is 20 times below the original `2e-4`, only three epochs run, and the fusion is conservative. There is no claim that this eliminates the risk.
4. **Candidate-recall ceiling.** TTA can only permute candidates. It cannot recover the substantial class of truths absent from every list.
5. **Post-hoc rather than native ensemble adaptation.** An appended-last cell cannot change the already-computed cell-15/20 decisions. It adds a final candidate-preserving overlay; this is not equivalent to rerunning all downstream layers with an adapted ensemble.
6. **Offline-to-LB transfer.** HANDOFF records repeated offline reranking wins that lost publicly, including `rr8full` 0.455 versus the 0.511 base. The small panel result below must not be used as LB evidence.
7. **Runtime uncertainty.** The target notebook has no stored output timings. Its guards extend to 8.65–8.80 h; VT computes `8.75 h - elapsed - 900 s`, an effective 8.5 h deadline, and reserves about 15 minutes for startup/neural/merge/export. It is therefore unsafe to assume hours remain, but also unsupported to claim an exact hidden-run duration. The TTA cell uses its own 8.85 h guard, 900 s cap, and a further two-minute margin; any inadequate budget leaves the base bytes alone.

## 5. Verdict and smallest viable version

**GO**, but only for this minimal fail-closed prototype:

1. Reload v80 after VT; select processed molecules with `library_max >= 0.9` and use the **frozen** rank-1 structure as the pseudo-positive.
2. Three listwise epochs on at most 100 confident molecules, with the candidate tower and most of the spectrum tower frozen.
3. Protect confident lists; rescore only the rest; rerank only positions 1–5 with a small z-score contribution.
4. Require finite losses/scores, complete candidate-set preservation, valid CSV, and sufficient wall-clock margin. Otherwise do nothing.
5. Commit runs are dry. In fast-commit mode the base exits earlier; in a smoke commit the appended cell explicitly writes a dry audit and does not train or alter `submission.csv`.

The offline result below does **not** justify spending a leaderboard submission by itself. It establishes executability and provides a null adaptation measurement on the only clean v80 panel subset available locally.

## 6. Offline check (no LB)

### Protocol and leakage control

The deployed public-v1 and v80 `final_model.pt` files are full-data refits and saw all 250 NP-panel identities. A full-250 result with those checkpoints would be leaky. Instead:

- Load v80 **`best_validation_model.pt`** (epoch 52, holdout stage).
- Intersect the 250 panel identities with the public kit's molecular validation split. This leaves **18 clean identities: 5 library-sure pseudo-labels and 13 evaluation molecules**; 232 train-split identities are excluded.
- Use `reference_in_other_libraries` candidate tables and the published top-60 `z(ranker_score)+0.15*popularity` order. Split at `lib_max >= 0.9`, take the incumbent leader as pseudo-label, and adapt for three epochs with the exact cell functions.
- Compare the adapted model against both the incumbent and an **unadapted v80 control using the identical fusion**. All 13 rest molecules remain in the denominator. Eight had fully resolvable top-five candidates and usable spectra; the other five are conservative no-ops in both neural arms.
- Bootstrap molecules, paired by molecule, 10,000 resamples, seed 20261129.

For descriptive context only, the full-panel split is 64 pseudo / 186 rest and 62/64 pseudo-labels are correct. **No full-panel adaptation metric is claimed.**

### Result

| Measure | Result |
|---|---:|
| Clean pseudo-label / rest molecules | **5 / 13** |
| Rest molecules eligible for neural scoring | **8** |
| Pseudo-labels correct | **5/5** |
| Incumbent rank-1 | **13/13 = 1.0000** |
| Unadapted v80 + fusion rank-1 | **12/13 = 0.9231** |
| Adapted v80 + fusion rank-1 | **12/13 = 0.9231** |
| **Adapted minus unadapted, paired Δrank-1** | **0.0000** |
| **95% paired molecule bootstrap CI** | **[0.0000, 0.0000]** |
| Fixes / breaks vs unadapted | **0 / 0** |
| Adapted minus incumbent | **−1/13 = −0.0769**, CI **[−0.2308, 0.0000]** |
| Training loss, epochs 1 -> 3 | **2.81323 -> 2.74016** |

The zero CI means there were no paired adapted/unadapted changes on these 13 molecules; it is not evidence of a generally zero effect. The clean subset is tiny and the incumbent is already perfect, so it cannot demonstrate rank-1 recovery. The published main ranker and its feature resources may themselves have seen the panel, so 13/13 is a replay control, **not** clean full-pipeline generalization. The unadapted overlay breaks one incumbent leader and adaptation neither fixes nor further breaks it. **No positive offline delta was measured.**

Artifacts:

- `analysis/deepseek/tta_offline_results.json` — complete metrics, protocol, losses, and descriptive full-panel split;
- `analysis/deepseek/tta_offline_per_molecule.csv` — all 13 paired outcomes;
- `analysis/deepseek/tta_offline.py` — reproducible check (`py -3.14 -B -X utf8 analysis/deepseek/tta_offline.py --bootstrap 10000`).

## 7. Prototype and verification

`kaggle/p500/tta_cell.py` is a standalone cell to append last. It:

- reloads v80 and trains only the 877,568-parameter surface above;
- is dry on commit, fail-closed on any rerun error/timeout/non-finite result;
- writes `tta_audit.json` and `[tta]` progress lines;
- preserves every candidate set and every library-sure list;
- writes exact original bytes to `submission_pre_tta.csv` before atomically replacing `submission.csv` only after complete validation.

`analysis/deepseek/test_tta_cell.py` passes four end-to-end cases using the real checkpoint and real panel spectra:

1. commit dry run preserves bytes and does not train;
2. missing query evidence fails closed with identical bytes;
3. nearly expired session fails closed with identical bytes;
4. an applied 8-pseudo-label, three-epoch run preserves candidates and confident rows, including a case where the current VT-like leader differs from the frozen certified leader.

Run the harness with:

```text
py -3.14 -B -X utf8 analysis/deepseek/test_tta_cell.py
```

No Kaggle command, network service, notebook edit, push, or submission was used.
