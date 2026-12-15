# Structural diff: our `kaggle/a511-nist` notebook (LB 0.511) vs the 7 public 0.511-class notebooks

Raw data: `analysis/deepseek/diff511_raw.txt` (produced by `analysis/deepseek/diff511.py`).
Ours: `kaggle/a511-nist/casmi26-a511-nist.ipynb` — 31 code cells (the `v30` lineage, Stage 7 also drops NIST rows).
Cell indices below are **0-based indices in the notebook's full cells array** (code + markdown), the same
index the raw file uses, so every row can be checked against the raw output.

## 1. What the comparison shows

- **All 8 notebooks run the identical hidden pipeline.** Each carries a `FROZEN_B64` blob (the public 0.465
  pipeline, 46 code cells) and its sha1 is `4bae860b6001` in every single notebook, ours included. So no
  notebook hides an extra stage; every difference below lives in the visible cells.
- **Two families.**
  - **D (descendants of ours):** `jiyuhao1213`, `dennis6886`, `sachchidanandadaki` — 33-34 code cells,
    16-17 byte-identical to ours, 8 changed, 1-2 new. These are the "small add-on" notebooks and the only
    ones where "our cell X → their cell X" is a meaningful comparison.
  - **U (the 0.510-era upstream):** `koushikrudra`, `ozertuu`, `evgendvorkin`, `mizeroluckygall` — 24-87
    code cells, different cell layout (stage helpers, one cell per stage, EDA in the two figure-heavy ones).
    Same stages as ours; their extra cells are either a stage we already have in a newer form (N-1c L1
    network, 0.500 extlib overlay) or a cell that is switched off (RR8).
- **Only 5 changes add something we do not already have**: the AXV adduct gate (3 notebooks), the RR8
  learned isomer reranker (4), the 3rd VT scorer (3), `NPX_LAM=0.27` (1) and `_NPX_ALT_MIN=0.64` (2).
  Everything else is plumbing, reporting, cosmetic edits, or a stage we already have in a newer form.
  Caveat that matters for ranking below: **RR8 is dead code in every notebook that ships it** — all 7 set
  `V8='MASS'`, and the cell guards the reranker with `if not RR8: pass`, so only the mass rank-1 rule (the
  half we already have) ever runs at 0.511.

## 2. Notebooks compared

| notebook | claimed score (first markdown cell) | parent it names | code cells | same / changed / new vs ours |
|---|---|---|---|---|
| `jiyuhao1213_casmi26-v168-kmax1-npf` | "Target LB: 0.518 - 0.520+"; title *Adduct Gated VNPs 518* | no URL; credits `rajrajak99/casmi26-apex-v2450-adduct-gated-vnps-518` | 33 | 17 / 7 / 1 |
| `dennis6886_...balanced-acquisition-evidence` | 0.511 (as the linked parent's score) | `jiyuhao1213/casmi26-v168-kmax1-npf` (V1) | 34 | 16 / 8 / 2 |
| `sachchidanandadaki_casmi26` | 0.511 (as the linked parent's score) | `jiyuhao1213/casmi26-v168-kmax1-npf` (V1) | 34 | 16 / 8 / 2 |
| `ozertuu_casmi26-0-511-from-peaks-to-structures` | "LB 0.511+ SOTA"; title claims the 3-scorer VT stack "matching Public LB #1 (`koushikrudra/lb-0-511-casmi-v80`)" | none | 25 | 2 / 12 / 10 |
| `koushikrudra_lb-0-51-casmi2-kmax-1` | no markdown at all (folder says 0.51) | — | 24 | 2 / 12 / 9 |
| `evgendvorkin_spectra-to-structures-deep-eda` | none | none (credits "an attributed public molecule-ranking pipeline") | 87 (58 figure/table-only) | 2 / 12 / 15 |
| `mizeroluckygall_spectral-similarity-top-25` | none | adapted from `evgendvorkin`'s analysis | 87 (49 figure/table-only) | 2 / 11 / 25 |

Two derived facts worth keeping: `dennis6886` = `jiyuhao1213` + `NPX_LAM=0.27` + `_NPX_ALT_MIN=0.64`
(cell-by-cell identical otherwise), and `sachchidanandadaki` = `jiyuhao1213` + `_NPX_ALT_MIN=0.64` + the
proof-JSON cell. Also: `ozertuu` credits its 3-scorer VT stack to `koushikrudra`, but `koushikrudra`'s own
`VT_CFG['NEURAL']` holds only 2 scorers — the third (`OURS_BUNDLE/final_model.pt`, 0.15) is ozertuu's own
addition, and it is absent from every descendant of our lineage.

## 3. Every distinct change, rank-1-relevant first

`rank 1` = can this change, on its own, put a different SMILES at rank 1 of the answer list.
Names: `den` = dennis6886, `jiy` = jiyuhao1213, `sac` = sachchidanandadaki, `koz` = ozertuu,
`kou` = koushikrudra, `evg` = evgendvorkin, `miz` = mizeroluckygall.

| # | change | which notebooks have it | what it does (from the code and its comments) | touches rank 1? |
|---|---|---|---|---|
| C1 | **New cell**: adduct evidence in the virtual tier's comparison (`_AXV_*`) | den, jiy, sac | in `gate` mode (`_AXV_MODE='gate'`, `_AXV_W/_AXV_CLIP=0.25/4.0`) it takes the first virtual structure not already in the pipeline's list, scores it and the leader with APRIOR's adduct log-likelihood (`ap_loglik`), clips the difference to ±4 nats, and turns it into the tier's `c1` margin: 1.25 if x≥0.5 (easier rank-1 promotion), 2.0 if x≤−1.5 (harder), else the rule's 1.5; counts `rank1_changed` | **YES** — it *is* the VT rank-1 promotion margin |
| C2 | **New cell**: RR8 learned same-formula isomer reranker (sha256-pinned `_RR8_FEATURES` / `_RR8_OVERLAY` / `_RR8_MODEL_Z`, a zlib+base64 LightGBM booster) | kou, koz, evg, miz | reorders only candidates sharing the leader's molecular formula (`fused = z(-log pos) + alpha*z(model score)`, `RR8_ALPHA=1.0`), library-matched train structures frozen (`RR8_LIB_TAU=0.9`), 1800 s budget; **inactive**: `RR8 = V8 in ('RR','BOTH')` and every notebook sets `V8='MASS'`, so the cell only writes `rr_features.py` / `rr_overlay.py` and the mass rank-1 rule runs instead | would touch rank 1 (same-formula swap), but is switched off in all 7 at 0.511 |
| C3 | **Knob**: 3rd VT scorer `[<OURS_BUNDLE>/final_model.pt, 0.15]` appended to `VT_CFG['NEURAL']` | koz, evg, miz | adds the already-loaded private v80 bundle as a third z-scored term (0.125 / 0.375 / 0.15) to the virtual-NP score | YES, indirectly — VT inserts at rank 1 by that score (`mode='score'`, `kmax=1`) |
| C4 | **Knob**: `NPX_LAM 0.35 → 0.27` | den | weaker NP blend in `npx_reorder`'s tail sort (`-gamma*ln(rank) + lam*clip(logit p_np)`) | no — the rank-1 swap is a discrete head move that never reads `lam`; this only reorders ranks 2-25 |
| C5 | Stage 8e rewrite of the VT cell (`ENABLE_VT`, knobs from globals, `_VT_SESSION_S` cap, `_axv_merge` wrapper, `vt_audit.json`) | den, jiy, sac | makes VT switchable, hands its merge to C1, and skips the tier entirely when <600 s of session remain | YES, indirectly — the tier is a rank-1 writer, and it can now not run |
| C6 | **Knobs hoisted to config**: `ENABLE_VT`, `VT_RULE`, `VT_CFG`, `VT_SMOKE_N`, `VT_SESSION_S`, `V30_PARITY_ROLLBACK` | den, jiy, sac | same values as ours, movable from one cell; `V30_PARITY_ROLLBACK` restores the v30 (0.506) order | no by itself |
| C7 | APRIOR cell: `globals()['_AXV_STATE'] = (models, cfeats, seen)` | den, jiy, sac | publishes APRIOR's fitted adduct models for C1 (commit runs fall back to the dry-run models) | no (feeds C1) |
| C8 | **Knob**: `_NPX_ALT_MIN 0.60 → 0.64` | den, sac | raises the p threshold an NP-table alternative must pass to be eligible for the NPX head swap (`if rank1 and p[0]<0.02 and not in_table[0]` → first alt with `p[i] > _NPX_ALT_MIN`) | **YES** — it gates the NPX rank-1 swap, but only makes that swap rarer |
| C9 | `BUNDLE` cell rewrite: fast-commit branch writes a synthetic 25-row unique-SMILES submission instead of `SystemExit`; `_seed_folders` now also skips `casmi-scorer-x1full` / `casmi26-scorer-v2-model` | den, jiy, sac (same edit in kou, koz, evg, miz) | keeps the two VT-only scorer folders from being taken for the spectrum model; the commit run ends with a valid file instead of raising | not on the scored rerun (changes which bundle counts as the neural scorer) |
| C10 | Report cell: `vt_audit.json`, Stage 8d E180X snapshot, longer snapshot-fallback chain | den, jiy, sac | reporting only | no |
| C11 | **New cell**: submission `sha256` → `000-campaign-proof.json` | den, sac | writes a provenance stamp for the produced `submission.csv` | no |
| C12 | Stage 7: drop a duplicated *unconditional* NIST filter | den, jiy, sac | the gated `EXTLIB_NIST_CLEAN` filter further down the same cell already drops the same rows — no behaviour change | no |
| C13 | NPF cell: drop a stale duplicated first comment line | den, jiy, sac | cosmetic | no |
| C14 | **Knob**: `COMMIT_MODE 'smoke' → 'fast'` | all 7 | commit run only; the scoring rerun always runs in full | no |
| C15 | **New cell**: `FIELD = {}` | kou, koz | placeholder for a figure removed for notebook size | no |
| C16 | **Knob**: `TEST_SIGNATURE = md5(sorted test ids)`, compared with a recorded constant | kou, koz | forces `IS_RERUN=True` when the test ids differ from the recorded run, i.e. a public-score run guard | no |
| C17 | **New cells**: EDA census (streamed peak batches, cohort build, isotope-envelope ablation, paired stats) | evg, miz | data auditing for the figures, no submission writes | no |
| C18 | **New cell**: `_NNET` N-1c L1 network (λ 0.35, arm D, `_NNET_LOCK1`) | kou, koz, evg, miz | same stage as our Stage 6c D-L1 (train anchors + edit-mass + 2-step + rank-1 lock), plus a batched loader and a RAM guard | no — equivalent to ours |
| C19 | **New cell**: 0.500 APEX extlib overlay (`TAU 0.80`, `TIER2_TAU 0.72`, `LIB_TAU 0.90`, ≤10 ppm, cos ≥ 0.80, ≥4 peaks) | kou, koz, evg, miz | the older dual-band rank-1 promotion; our Stage 7 is the adduct-aware ExtLib2 successor of it and uses the same thresholds (`EXTLIB_TAU`, `EXTLIB_LIB_TAU`) | superseded by our Stage 7 |
| C20 | `MODULES['runner.py']` enlarged (imports `subprocess`, carries the v80 swap inside the runner) | kou, koz (+evg, miz) | launches the frozen pipeline; ours performs the same swap in the visible cell | no |

## 4. Exact code locations

| # | knob or new cell | location (notebook, cell index, first line of the cell) |
|---|---|---|
| C1 | new cell | den 43 / jiy 42 / sac 43 — `# ===== ours (this notebook): adduct evidence in the virtual tier's comparison =====` |
| C2 | new cell | kou 13 / koz 14 — `# ── v8 · mass rank-1 rule + learned isomer reranker (romanrozen), guarded and checked ───`; evg 154 / miz 153 — `# v8 · mass rank-1 rule + learned isomer reranker (romanrozen), guarded and checked` |
| C3 | knob `VT_CFG['NEURAL']` | koz 25 / evg 174 / miz 173 — `# ===== VIRTUAL NATURAL-PRODUCT TIER (casmi26-vt0) =====` (koz 25) / `# VT0 · virtual natural-product candidate retrieval` (evg, miz) |
| C4 | knob `NPX_LAM` | den 4 — `# ── Configuration ─────────────────────────────────────────────────────────────` |
| C5 | changed cell | den 44 / jiy 43 / sac 44 — `# ── Stage 8e: Virtual Natural-Product Tier (ishankarnick 0.509 LB, casmi26-vt0) ────` |
| C6 | knobs | den 4 / jiy 3 / sac 4 — `# ── Configuration ───…` |
| C7 | one added line | den 34 / jiy 33 / sac 34 — `# ── Stage 8a: APRIOR Empirical Adduct-Pattern Prior (goodpjw2008 / omerfarukmerey 0.500 LB, Ranks 2-25) ──` |
| C8 | knob `_NPX_ALT_MIN` | den 38 / sac 38 — `# ── Stage 8c: NPX Learned Natural-Product Likeness (kozykappa 0.505 LB) ────` |
| C9 | changed cell | den 16 / jiy 15 / sac 16 — `BUNDLE = materialise_sources()`; kou 7 / koz 8 / evg 142 / miz 141 |
| C10 | changed cell | den 46 / jiy 45 / sac 46 — `# What each layer did in this run, read from the files the stages wrote.` |
| C11 | new cell | den 56 / sac 56 — `from pathlib import Path as _proof_path` |
| C12 | changed cell | den 28 / jiy 27 / sac 28 — `# ── Stage 7: Dual-Band External Spectral Library Promotion (Adduct-Aware ExtLib2 TAU=0.78, K=3), CES-FSE & TA…` |
| C13 | changed cell | den 40 / jiy 39 / sac 40 — `# ===== ours: NPF - natural-product FAMILY prior …` |
| C14 | knob `COMMIT_MODE` | den 4 / jiy 3 / sac 4 / kou 0 / koz 1 / evg 132 / miz 131 |
| C15 | new cell | kou 3 / koz 4 — `FIELD = {}   # readers-only figure of the field removed (notebook size limit)` |
| C16 | knob | kou 1 / koz 2 — `# ── Session: paths, run mode, design tokens and small display helpers ────…` |
| C17 | new cells | evg 8, 21, 23, 24, 25, 70, 71 / miz 7, 20, 22, 23, 24, 69, 70 (plus miz 38, 40, 49, 84, 103, 111, 120, 124) — e.g. `# Build a reproducible, enriched cohort. …`, `def safe_peaks(row):` |
| C18 | new cell | kou 14 / koz 15 / evg 156 / miz 155 — `_NNET_NOTEBOOK = True` |
| C19 | new cell | kou 15 / koz 16 / evg 158 / miz 157 — `# ===== 0.500 APEX OVERLAY: DUAL-BAND EXTERNAL SPECTRAL LIBRARY RANK-1 PROMOTION =====` |
| C20 | module blob | kou 4 / koz 5 — `# ── Pinned sources (generated; hidden in the viewer) ───…` (`MODULES['runner.py']`) |

## 5. The three changes most likely to add a molecule at rank 1

1. **C1 — the AXV adduct gate (den 43, jiy 42, sac 43).** It is the only new rank-1 mechanism in the set
   that is actually *switched on*: everything else that touches rank 1 is a re-weighting of an existing term
   (or, for RR8, a disabled cell). It costs one new cell (73 lines), one line in APRIOR and two lines in the
   VT cell, and it turns a signal the pipeline already fits (APRIOR's per-adduct log-likelihood, currently
   used only for ranks 2-25) into the margin for promoting a virtual structure to rank 1. Both notebooks that
   point at `jiyuhao1213` as parent ship it unchanged, and jiyuhao's header advertises exactly this
   ("`c1` dynamically set based on adduct loglik delta") as the 0.518 change; it also fails safe (any
   exception falls back to the tier's own merge), so the downside is bounded at 0.
2. **C3 — the 3rd VT scorer at weight 0.15 (koz 25, evg 174, miz 173).** Zero new data: the v80 bundle is
   already materialised as our spectrum model, so this is one more logit pass over the VT candidate window.
   VT is the stage that inserts at rank 1 by score, so a third, decorrelated scorer changes *which* structure
   is inserted — the widest rank-1 reach per line of code, and `ozertuu` attributes its 0.511+ to exactly this
   in its title.
3. **C2 — the RR8 learned isomer reranker (kou 13, koz 14, evg 154, miz 153).** The one *learned* rank-1
   writer in the set: an embedded LightGBM booster scores same-formula isomers on spectrum↔candidate
   features and can swap the leader, with library-matched structures frozen. It is also the cheapest of the
   three to test — the model, features and overlay are all in the cell and the only switch is `V8='RR'` (or
   `'BOTH'`) instead of `'MASS'`. I rank it third only because **all four notebooks that ship it keep it
   switched off**, and their own comment calls it "destructive"; their 0.511 comes from the mass rule we
   already run. So it is an untried arm with real rank-1 reach, not evidence-backed.

Two corrections to the "cheap knob" instinct, both from reading the code rather than the notebooks' prose:
`NPX_LAM` does **not** reach rank 1 (the NPX head swap is a discrete move; `lam` only sorts the tail), while
`_NPX_ALT_MIN` **does** — it is the p threshold that lets an NP-table alternative displace the NPX leader, so
`dennis`'s 0.64 only makes that displacement rarer. Neither is a candidate for adding a rank-1 molecule.
