# Big idea K — dig into PubChem by spectrum, not popularity

## Verdict: **NO-GO**

A held-out spectrum scorer does lift class-3 truths out of the PubChem popularity tail, but not far enough
and not into enough slots. On all 100 held-out timsTOF class-3 truths that are in the tier:

| ranker | top-5 | top-25 | top-60 | top-200 | median rank | MRR@25 | MRR@60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| popularity only (`lsid + lpmid`) | **1 %** | **2 %** | **4 %** | **7 %** | 3,297 | 0.0039 | 0.0044 |
| spectrum only (sanpier best-validation) | **4 %** | **10 %** | **18 %** | **35 %** | 623 | 0.0302 | 0.0324 |
| blend (`z(score) + 0.15·pop`) | **3 %** | **11 %** | **24 %** | **35 %** | 492 | 0.0235 | 0.0268 |

The headline number is the best realistic gain, **+0.0115 MRR** for spectrum-only at top-60
(`0.4 × 0.887 × 0.0324`). That is below the +0.015 bar, and it overstates what the notebook can use:
the shipped merge inserts only **five** PubChem candidates, so the same score run through the actual
slots gives **+0.0048** (optimistic aggressive slots; +0.0031 for the blend). The deep ranker recovers
the truth into the top-60 six times more often than popularity does, but it usually lands at rank
20–60, where the channel has no slot. No notebook change is justified by this evidence.

---

## 1. How the frozen notebook picks PubChem candidates

`FROZEN_B64` in `kaggle/a511-nist/casmi26-a511-nist.ipynb` (cell 12) decodes to a 59-cell notebook,
written to `analysis/deepseek/frozen_decoded.py`. The PubChem step is frozen cell 34 (`CORE` +
`V17_PATCH`); readable extracts are `big_depth_probe_core.py`, `big_depth_v17_patch.py`, and
`frozen_decoded_cells.txt`.

- **Window:** ±10 ppm around the median neutral mass of the molecule’s spectra, no subsampling
  (`big_depth_probe_core.py:85–93`; `PPM = 10.0` at line 23).
- **Pre-cut, pass 1:** all window rows are fingerprinted with the ECFP4 block of the 6,930 selected
  bits and scored by the FPNet partial logits. The top `PC_N1 = 5000` are kept
  (`big_depth_probe_core.py:22, 107–121`). The core docstring still says “1000”; the executable constant
  is 5000.
- **Popularity union:** v17 additionally unions the window’s top `POP_UNION = 200` rows by documentation
  popularity into that pass-1 set (`big_depth_v17_patch.py:82–84`; `POP_LAM, POP_UNION = 0.15, 200` in
  frozen cell 34). So the pre-cut is **5,000 by partial spectrum score plus 200 by popularity**, not a
  popularity top-K.
- **Scorer after the cut, pass 2:** full 6,930-bit selected fingerprint dotted with the same predicted
  FPNet `z`, then `zf = zscore(fz)` and `sc = zf + 0.15 · (pc_lsid + pc_lpmid)`
  (`big_depth_v17_patch.py:86–112`). The comment says “log1p”, but the code adds the raw counts.
  Structures are deduplicated by the scorer’s tautomer-canonical key and pool members are skipped; the
  list stops at 25 (`big_depth_v17_patch.py:115–127`).
- **Which molecules use it:** the final merge only admits a molecule whose library score is
  `lib_max < LIB_TAU = 0.9` (`frozen_decoded_cells.txt:14, 293–304, 1611–1617`). It interleaves the
  PubChem list into five fixed slots (`SLOTS_GENTLE = [4,8,12,16,20]`, or
  `SLOTS_AGG = [2,4,6,8,10]` when the channel margin exceeds `REL_TH = 600`). A candidate is promoted to
  rank 1 only if `S > 6` and `pop ≥ 5`, or its raw margin exceeds 150
  (`frozen_decoded_cells.txt:1573, 1619–1635`). This five-slot limit is why top-60 recovery does not
  translate into five-slot recall.

The 6,930-bit fingerprints that exist locally are for the 710 k pool, not the 105.9 M PubChem tier.
The tier ships only `pc_mass.npy`, `pc_off.npy`, `pc_smiles.npy`, so tier candidates must be
fingerprinted at inference time or precomputed into a new attached dataset.

## 2. Cheap deep ranker, held out by construction

**Scorer.** `ext/sanpier__casmi-spectrum-model-v1/best_validation_model.pt`, the checkpoint trained
without its validation identities. The refit `final_model.pt` was not used because its own metadata says
it includes the former validation identities.

**Population.** The class-3 table has 4,243 public-train structures absent from the 710 k pool; 897 are
timsTOF. Canonicalising their SMILES with sanpier’s own `features.structure` puts **707 in sanpier train
and 100 in sanpier validation**. I used all **100 held-out truths**, not a 300 sample. Their raw
competition InChIKey-14 is found in the exact ±10 ppm PubChem window for **100/100**; I matched the raw
key because the scorer’s tautomer-canonical key agrees with the competition key for only 3/100. The
canonical alias was used only for the train/validation membership proof.

**What was ranked.** Every row in the ±10 ppm window, not a popularity top-K. The 100 windows contain
1,510,323 rows, mean **15,103 rows / 12,346 distinct stored keys** per molecule (median 14,035 rows).
Rows were reduced to one entry per stored `pc_ik14` (max score), and the truth rank was taken among those
keys. Fingerprints are stereo-stripped Morgan radius 2, 2,048 bits; tautomer canonicalisation was omitted
because it turned one window into a >15-minute job, and this is the cheap-ranker test. That transform
mismatch is a caveat; it can only lower the scorer’s measured performance, not create a leak.

**Scores.** The model produces query embedding `z` and predicted fingerprint `p`; each candidate gets
`(encode_molecules(fp) · z)/0.1 + 2·(fp · p)/2048`, the scorer’s own inference formula. Popularity is
the frozen raw prior `pc_lsid + pc_lpmid`; the blend is the frozen formula `z(score) + 0.15·pop`.
No weight was tuned on these labels.

**Leak proof.** The 100 truths’ canonical keys all occur with `split == "validation"` in
`ext/sanpier__casmi-spectrum-model-v1/molecules.parquet`; the 707 other class-3 timsTOF truths are in
`split == "train"` and were excluded. `training_result.json` states the refit model includes former
validation identities, so only `best_validation_model.pt` is clean for this test. No fold-safe FPNet
checkpoint is present under `ext/`; `fpnet_full1.pt` was not used because its training membership is not
certified.

**Result.** The table at the top. Popularity leaves 96 % of truths outside top-60; spectrum-only cuts
that to 82 % outside top-60 and the blend to 76 %. But the channel outputs 25 and inserts 5, so only
3–4 % land in a usable slot. Of the 24 blend truths reaching top-60, the conditional mean reciprocal
rank is 0.112 (roughly rank 9); of the 4 spectrum-only top-5 truths, the conditional MRR is 0.675, but
the slot merge halves each one.

## 3. Gain arithmetic

`big_presence.md` gives `gain = 0.4 × q × MRR`, with `q = 796/897 = 0.887` for the timsTOF class-3
stratum in PubChem and the hidden class-3 share already folded into 0.4 (50/125). Using MRR over the
100 covered truths:

| ranker | MRR@60 | expected gain | what it means |
|---|---:|---:|---|
| popularity | 0.00436 | **+0.0015** | today’s prior |
| spectrum-only | 0.03244 | **+0.0115** | best scorer-only number; still below +0.015 |
| blend | 0.02683 | **+0.0095** | more top-60 recall, lower reciprocal rank |
| spectrum-only, five-slot merge | 0.01350 | **+0.0048** | optimistic `SLOTS_AGG` insertion at 2/4/6/8/10 |
| blend, five-slot merge | 0.00875 | **+0.0031** | same merge, measured blend ranks |

The five-slot rows are the realistic integration number: a PubChem candidate at scorer rank 1 is emitted
at output rank 2, rank 2 at 4, and so on. Promotion can rescue a top-1 candidate to output rank 1 when
`pop ≥ 5` and `S > 6`; even granting that to both spectrum-only top-1 truths adds at most about +0.0035,
leaving the total near **+0.008**, still short of +0.015. To clear the bar with 24 % top-60 coverage, the
conditional reciprocal rank would need to be about 0.176 (harmonic mean rank ≈ 5.7) *and* the channel
would need more than five slots; neither is present.

This is the same failure mode as the closed wide-PubChem direction, but measured more sharply: the
spectrum model is genuinely better than the documentation prior, yet most gains remain at ranks 25–200,
outside the submission budget.

## 4. Kaggle cost

`data/test.parquet` has **1,213 rows / 400 molecules**, all timsTOF (mean 3.0 spectra per molecule), not
2,500. At the measured 15,103 rows per molecule, a full run is **6.04 M candidate rows**.

Local CPU timings over the 100 windows (8 workers, 16 cores):

- fingerprinting: **7.66 s / molecule** (86 % of cost)
- model scoring: **0.98 s / molecule**
- total: **8.85 CPU-s / molecule**, 0.646 ms per candidate row, **122 s wall for 100 molecules**
- projected 400 molecules: **~8 min** at 8 workers, **~15–16 min** at 4 workers. Memory is one
  15 k × 2,048 float32 block (~124 MB) plus the model per worker, under ~1 GB per worker.

That fits comfortably inside the 9 h budget. But it requires RDKit fingerprinting of the tier at
inference; the existing 6,930-bit tier fingerprints do not exist locally (only the 710 k pool has them),
so a precomputed tier-fingerprint dataset would be needed for a production version. The local estimate
is CPU-only; a T4 would make the model part faster, not the RDKit part.

## 5. Notebook change if this had been GO

None. With the measured numbers, changing cell 34 or cell 43 would spend 6 M RDKit calls for an expected
+0.005 to +0.011, below the +0.015 requirement and with the same offline-wins/leaderboard-loses risk as
the wide-pool experiment. The only defensible follow-up would be a different candidate budget (more than
five PubChem slots) or a ranker that moves truths into the top 5, not merely the top 60; the present
evidence does not support shipping either.

## Files and reproducibility

- `analysis/deepseek/frozen_decoded.py` — decoded `FROZEN_B64` notebook.
- `analysis/deepseek/big_depth_probe_core.py` — frozen PubChem `CORE`.
- `analysis/deepseek/big_depth_v17_patch.py` — exact v17 pass-1/pass-2/prior code.
- `analysis/deepseek/big_depth_decode.py`, `big_depth_extract_core.py`, `big_depth_extract_v17.py` —
  decode/extract helpers.
- `analysis/deepseek/big_depth_prep.py` — held-out population and spectra.
- `analysis/deepseek/big_depth_windows.py` — presence and popularity ranks on all 100 windows.
- `analysis/deepseek/big_depth_bench.py` — full-window held-out scorer run.
- `analysis/deepseek/work/big_depth_bench.json` — per-molecule ranks and timings.
- `analysis/deepseek/big_depth_stats.py`, `big_depth_gain.py`, `big_depth_top5.py` — gain and top-k
  summaries.

Run: `py -3.14 -X utf8 analysis/deepseek/big_depth_bench.py --workers 8`.
