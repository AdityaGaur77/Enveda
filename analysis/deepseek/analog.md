# ANALOG — MS2Query-style analogue voting sorts the deep PubChem tier

Read: `TASK_ANALOG.md`, `absent.md`, `big_depth.md`, `budget.md`, `strongbase.md`; `work/big_depth_bench.json`,
`work/big_depth_{windows,population,tims_spectra}.parquet`; `ext/ahmedberatozer__casmi26-pubchem-tier/`
(`pc_mass.npy`, `pc_off.npy`, `pc_smiles.npy`); `ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/`
(`pc_ik14`, `pc_lsid`, `pc_lpmid`); `work/siteloc/{lib.npz,keys.parquet}`; `HANDOFF.md:1322-1332`;
`research/GRAFT_RESEARCH_LOG_2026-11-10.md` (E6); `work/parent512/`.

## Verdict: **GO** — signal and patch

Ranking the ±10 ppm tier by structural similarity to the structures of the **nearest measured library
spectra** moves the truth from median rank **622** to median **4**, puts it in the tier top-5 for
**59/100** molecules, and is worth **+0.0775** through the frozen 5-slot merge **with the choices the
notebook actually ships** (consensus library, `[M+H]+`/`[M-H]-` only, `cos⁴` weights). That is
**5.2× the +0.015 bar** and **16× the best previously measured tier channel** (`big_depth` +0.0048).
The ideal-retrieval variant measures +0.0877. On the deployed arm, fusing the analogue term with the tier
score adds another +0.008 (λ=0.75 → +0.0856); the ideal fusion adds +0.003.

Not a leak: the truth's own compound is absent from the neighbour lists, **0 of 6,000** neighbour pairs
share a constitution with the truth (canonical SMILES *and* standard InChI both differ; max Tanimoto
0.898), and the channel gains **exactly zero** on the 17/100 molecules with no analogue below Tanimoto
0.30. It is a close-analogue detector, not a prior.

Two things are not measured and must not be claimed: the hidden test set's analogue density (§7) and the
stability of the merge assumption on the real board (§8). Treat +0.0775 as an upper bound measured on
100 timsTOF class-3 truths, not a promised board move.

The visible file cannot arbitrate: all 400 `data/test.parquet` spectra are exact `train.parquet` copies and
**380/400** of the molecules (**99 %** of those the cell can score, `[M+H]+`/`[M-H]-`) have their own
structure inside the ±10 ppm tier, so there the cell is an **identity lookup**, not analogue voting. If the
hidden test is built the same way the patch is a lookup there too (much larger effect); if it is not,
+0.0775 is the number. See §7.

---

## 0. Instrument and leak status

| item | value | status |
|---|---|---|
| bench | `big_depth`: 100 held-out sanpier-validation timsTOF class-3 truths | **CLEAN** (`best_validation_model.pt`; truth never in its training split) |
| tier window | PubChem ±10 ppm around the truth mass: median **14,034 rows / 11,534 distinct keys** (2,404-35,855 rows) | same instrument as `absent.md` |
| tier score | v66 SIM `(z·fp)/T + w·(fp·p)/bits`; blend = z(score) + 0.15·pop | reproduces `big_depth_bench.json` **100/100** on `rank_pop`/`rank_model`/`rank_blend` (max abs diff 0.0) |
| merge metric | `mrr5 = mean(1/(2·rank) for rank≤5 else 0)`, `gain = 0.4 × (796/897) × mrr5` | frozen; base model 0.0135 → +0.0048, blend 0.00875 → +0.0031 |
| visible test | `data/test.parquet`, 400 molecules; 400/400 are exact `train.parquet` copies | **NOT CLEAN**: a train carve-out, so the cell is an identity lookup there (see §7) |

The analogue channel is **CLEAN by group exclusion, not by detraining**. The truth's spectrum *is* in the
library; any neighbour identical to the truth would be a leak. Two audits close that:

1. **Tanimoto audit** (`analog_leakaudit.txt`): 0/6,000 pairs above 0.95, max 0.898.
2. **Constitution audit** (`analog_identity.txt`): stereo-stripped canonical SMILES **and** standard InChI
   (`/SNon`) both differ for all 6,000 pairs — **0 identical constitutions**, 0 keys with one. The 14
   pairs at Tanimoto ≥0.70 are 12 structurally distinct analogues (only one shares a formula with the truth).

The neighbour that drives a rank-1 hit is always a **different compound**.

## 1. Why the tier is the right target

`absent.md`: 894/894 timsTOF class-3 truths are in the pool; the truth sits at **median rank 622** of the
±10 ppm tier under the best held-out spectrum scorer, and the frozen merge gives that channel 5 slots
(output ranks 2,4,6,8,10), worth +0.0048. The bucket is 38.8 % of the board. Forty percent of window
candidates share the truth's exact mass and formula neighbourhood, so a fingerprint-prediction model
cannot separate them at depth.

The analogue channel replaces "predict the spectrum of each candidate" with "ask which candidate the
measured spectra of known compounds point at". Those are independent signals, which is why the effect is
large where the spectrum model is at chance.

## 2. Result with ideal retrieval (CLEAN)

### 2a. Truth rank in the tier window (100 molecules)

| arm | top-1 | top-5 | top-25 | top-60 | median rank |
|---|---|---|---|---|---|
| popularity (`pc_lsid+pc_lpmid`) | 0 % | 1 % | 2 % | 4 % | 3,297 |
| v66 SIM spectrum model (`rank_model`) | 2 % | 4 % | 10 % | 18 % | 622.5 |
| blend (`z(score)+0.15·pop`) | 1 % | 3 % | 11 % | 24 % | 491.5 |
| **analogue, top-5 neighbours, max-weighted Tanimoto** | **42 %** | **60 %** | **71 %** | **71 %** | **2** |
| analogue fused with model z, λ=0.75 | 43 % | 62 % | 71 % | 72 % | 2 |

The all-or-nothing shape (71 % at rank 25 and 71 % at rank 60) is the signature of a *lookup*: when the
library holds an analogue the truth is usually first or second; when it does not, the truth is nowhere.

### 2b. 5-slot merge gain

| arm | mrr5 | gain | marginal over base | paired bootstrap Δ vs `rank_model` | 95 % CI on gain |
|---|---|---|---|---|---|
| spectrum model (base) | 0.0135 | +0.0048 | — | — | +0.0004 … +0.0106 (`absent.md`) |
| blend (base) | 0.00875 | +0.0031 | — | — | — |
| **analogue only** | **0.2470** | **+0.0877** | +0.0829 | +0.2335 [+0.1863, +0.2808] | **+0.0661 … +0.0996** |
| analogue + model z, λ=0.75 | 0.2554 | +0.0907 | +0.0859 | +0.2419 [+0.1965, +0.2890] | +0.0697 … +0.1026 |

Paired bootstrap, 4,000 draws, molecule level; `p(Δ≤0)=0.000` for every analogue arm. The last column is
the paired Δ distribution rescaled by `0.4 × 796/897`; the point estimate is the observed mrr5, which is
why the interval is not centred on it. Rescue/break against the base tier top-5: **58 rescued, 2 broken**
(analogue only); 59/1 (fused).

The gain is almost entirely rank-1: 42 molecules at rank 1 × 0.5 = 0.0745 of the 0.0877; rank 2 adds
0.0098; ranks 3-5 add 0.0034.

### 2c. Fusion ladder and neighbour count

| λ | 0.10 | 0.20 | 0.30 | 0.50 | 0.75 |
|---|---|---|---|---|---|
| gain | +0.0283 | +0.0569 | +0.0711 | +0.0848 | +0.0907 |

Monotone, still rising at the top of the grid. On the blend base the same ladder gives +0.0096 / +0.0254 /
+0.0490 at λ = 0.05/0.10/0.20 — no better.

| k (neighbours) | 1 | 5 | 10 | 30 | all 60 |
|---|---|---|---|---|---|
| truth top-5 | 56 % | **60 %** | 60 % | 52 % | 50 % |
| gain | +0.0770 | **+0.0877** | +0.0836 | +0.0718 | +0.0665 |

Five is the sweet spot, and it is exactly the notebook's `_NNET_LIB_K = 5`.

## 3. Where the gain comes from

Bucketed by the Tanimoto of the **nearest structurally distinct analogue** to the truth (CLEAN):

| nearest analogue Tanimoto | n | model top-5 | analogue top-5 | analogue mrr5 | gain contribution |
|---|---|---|---|---|---|
| < 0.30 | 17 | 0.00 | 0.00 | 0.0000 | **+0.0000** |
| 0.30 – 0.45 | 22 | 0.05 | 0.32 | 0.1155 | +0.0090 |
| 0.45 – 0.60 | 37 | 0.03 | 0.78 | 0.3117 | +0.0409 |
| ≥ 0.60 | 24 | 0.08 | 1.00 | 0.4427 | +0.0377 |

- **61/100** queries have a distinct analogue at Tanimoto ≥ 0.45 (24 at ≥ 0.60, 83 at ≥ 0.30); median
  nearest-analogue Tanimoto **0.512**. 87 % of the gain comes from those 61.
- On the 17 with no analogue the channel is inert — it is not acting as a prior, a popularity term or a
  mass prior.
- The failures are **spectral isomers, not weak matches**: top-1 neighbour modified cosine is median
  0.923 (p10 0.806, min 0.678), and the success rate is flat in cosine (≥0.90 → 58 % top-5, ≥0.95 → 69 %).
  You cannot gate the channel on neighbour cosine; the false positives are cosine-0.98 isomers.
- The score is dense in a thin head: median 12,402 distinct keys carry a non-zero score and a median of
  only **8.5** keys score above 0.30. The 5-slot cut is a thin head over a low-scoring background; when
  the truth is first its score (0.3-0.7) is well clear of the 5th candidate, and the 5th/6th gap of the
  non-truth candidates is 0.002-0.10.

## 4. Deployed choices, re-measured (CLEAN)

`analog_deployed.py` + `analog_deployed_score.py` re-run the whole bench with the notebook's own code
paths, not the bench's:

| choice | bench | deployed (notebook) |
|---|---|---|
| library | ≤3 spectra per key+adduct, 10 adducts, top-30 peaks, √+L2 | `load_library`: consensus per (inchikey14, adduct), 8 rows merged, **`[M+H]+`/`[M-H]-` only**, top-120 bins (0.01 Da), √+L2 |
| query spectra | 3 largest single spectra | `build_spectra`: every test row of the group, concatenated |
| neighbour search | exact modified cosine, any adduct, 60 kept | `library_raw_edges` (τ 0.6, top-100 prefilter, ≥6 matches) + exact modified cosine |
| weight | linear `cos` | `cos⁴` |

Cost and coverage on this box: library build **225 s** (243,924 `[M+H]+` + 98,447 `[M-H]-` consensus
entries, 261,867 structures), edges **20 s** for 100 queries. 91/100 bench queries have a `[M+H]+` or
`[M-H]-` spectrum at all; 89/100 get ≥1 neighbour, **82/100 get five**. Top-1 neighbour modified cosine
median **0.863** (ideal 0.923).

| arm | ideal retrieval (linear cos) | deployed (`cos⁴`) | deployed (linear cos) |
|---|---|---|---|
| analogue top-1 / top-5 / median rank | 42 % / 60 % / 2 | **34 % / 59 % / 4** | 37 % / 59 % / 2 |
| analogue mrr5 | 0.2470 | **0.2184** | 0.2303 |
| **5-slot gain (what the patch does)** | **+0.0877** | **+0.0775** | +0.0818 |
| paired Δ vs `rank_model` [95 %] | +0.2335 [+0.1863,+0.2808] | **+0.2049 [+0.1617,+0.2499]** | +0.2168 [+0.1705,+0.2642] |
| rescued / broken top-5 | 58 / 2 | **56 / 1** | 57 / 2 |
| fused with model z, λ=0.75 | +0.0907 | +0.0856 | +0.0879 |

So the deployed retrieval and weighting cost **0.010 of the +0.0877** (12 %). The loss is concentrated in
rank 1 (42 % → 34 %) and not in top-5 (60 % → 59 %): the 9 queries with no `[M+H]+`/`[M-H]` spectrum and
the 7 with fewer than five neighbours lose the near-certain ranks, while the rest still land in the top 5.
The `cos⁴` weighting is slightly worse than linear on this bench (−0.004) but is what the notebook already
uses elsewhere and what the local cell runs.

## 5. The patch

`analysis/deepseek/analog_cell.py` → appended as cell 31 of
`analysis/deepseek/casmi26-p514-kz.analog.ipynb` (30 → 31 cells; original 30 byte-identical;
**1,018,394 bytes**, limit 1,048,576, headroom 30,182).

What it does:

1. `build_spectra(test, ids)` and `load_library(train.parquet)` — the notebook's own functions; the same
   library the `nnet` stage builds, so no new asset for the neighbours.
2. `library_raw_edges`, then best cosine per (query, structure), top 5 — keeping the **adduct** of the
   winning edge so the ±10 ppm window uses the right neutral mass (precursor ∓ 1.00728).
3. PubChem tier: `pc_mass.npy` / `pc_off.npy` / `pc_smiles.npy` found under `/kaggle/input`; window =
   ±10 ppm; Morgan r2 2048 (stereo-stripped) for every distinct window structure; score =
   `max_j cosⱼ⁴ · Tanimoto(row, structureⱼ)`; dedupe by canonical SMILES (max score); drop structures
   already in the 25.
4. Insert the top 5 at **output ranks 2,4,6,8,10**, truncate to 25, dedupe, keep rank 1 untouched.
5. Write `analog_audit.json`.

Guards (fail-closed): missing tier arrays / `test.parquet` / `train.parquet` → no-op; any exception →
original `submission.csv` bytes kept; commit is atomic (`os.replace` after a byte re-read and a backup
`submission_pre_analog.csv`); lists validated (1-25, no duplicates, molecule order unchanged); round-trip
`read_csv` check before the replace. Session guard: `_analog_left()` mirrors the notebook's
`8.75 h − elapsed − 300 s`, the stage is skipped outright if < 300 s remain, and the working budget is
`min(5400 s, left − 900 s)` — past it the workers return empty and only the molecules already scored are
merged.

Cost: 225 s library + ~3 min edges for 897 queries + 154 s per 100 queries of tier scoring on 6 workers
→ **≈ 45-60 min** end to end on a 4-vCPU Kaggle box. Requires the `ahmedberatozer/casmi26-pubchem-tier`
dataset attached (847 MB + 848 MB + 5.5 GB); without it the cell is a recorded no-op.

**Local run (3 visible molecules).** `analog_local_test.py`: a synthetic submission with 25 distinct
alkane SMILES per molecule → `status='applied'`, **3/3 lists changed**, 15 new candidates, every new
leader at output rank 2, 25 distinct candidates kept per molecule, molecule order unchanged, 37,373 tier
rows scored in 236.4 s single-worker (225 s of that is the library build). All three anchors were
identity anchors (`cos⁴ ≥ 0.999`): on this file the cell's rank-2 insertion is the query's **own library
copy**, i.e. the twin — a high-confidence, wrong isomer if the truth is an isomer. That is the identity
regime of §7 and the reason the bench removes that spectrum.

**Guard tests** (`analog_guard_test.py`, submission SHA-256 unchanged in all three): `NB_T0` nine hours
ago → `skipped: session guard`; empty input dir → `no PubChem tier asset`; missing `submission.csv` →
`no submission.csv`. No library build, no write.

Why `pos` and not `score`: the benched arm is analogue-**only** ranking, whose scale is unrelated to the
pipeline's window z-score. `pos` is exactly the frozen merge that was measured (`r → 2r`); `score` would
need a calibration that has not been measured.

## 6. `HANDOFF.md`'s 12 % cross-mass parent retrieval and `parent512` — a different use

`HANDOFF.md:1325-1330`: best parent ≥ 0.7 at k=20 for **12 %** of molecules with the sanpier two-tower
over the whole pool; measured-library modified cosine 39 %, simulated library 21 %, union 46 %, oracle
74 % (≥0.7) / 95 % (≥0.5); graft reach under caps 0.465 / 0.292 / 0.529.

`work/parent512`: 341,334 consensus spectra from 1,790,273 `[M+H]+`/`[M-H]-` rows; 259,836/274,186 keys
(94.8 %) have a usable parent spectrum; derivative→parent modified cosine median 0.580, ≥0.5 in 58.0 %,
AUC 0.951; same-structure bound median 0.925 / AUC 0.998; derivative→random parent 0.033.

| | parent retrieval for graft | analogue scoring (this work) |
|---|---|---|
| output | one structure to *generate from* | a vote over candidates that already exist |
| requirement | parent one edit away, edit in the transform table | none — any structural distance helps |
| success metric | parent ≥0.7 (74 % oracle), then rebuild under caps | truth rank in the tier window |
| fails when | no parent within the edit table | no analogue in the library (17/100 here) |
| measured | 12 % (two-tower), 21-46 % (measured/sim/union) | 61/100 have a ≥0.45 analogue; 59/100 top-5 deployed |

The 12 % figure says nothing about this channel. The comparable number is the analogue density (§3),
which is *not* the same as "a parent ≥0.7 exists" (39 %).

## 7. What the visible test set can and cannot say (NOT CLEAN)

`analog_testq.txt`: 80 random `data/test.parquet` molecules, the same retrieval, **no key exclusion**
(there is no truth to exclude at inference):

| | visible test (80/400) |
|---|---|
| exact `train.parquet` copy of the test spectrum (same precursor, adduct, m/z array) | **400/400 molecules** |
| own structure (InChIKey-14) is a row in its ±10 ppm tier | **380/400 (95.0 %)**, and **380/384 (99.0 %)** of the `[M+H]+`/`[M-H]-` molecules the cell can score |
| top-1 library modified cosine | **1.000 for all 80** (p10 1.0) |
| distinct keys at ≥ 0.85 | median **12** (1-120) |
| distinct keys at ≥ 0.90 | median **5** (1-75) |
| mean pairwise Tanimoto among the ≥0.85 keys | **0.375** (per-query mean) |
| queries with a pair > 0.95 | **0/80** |

`testq_copy.txt`: 8/8 spot-checked test rows are **exact copies** (same precursor to 1e-4, same adduct,
identical m/z array) of a `train.parquet` row with an InChIKey-14, all `enveda-180`. `testq_zip.txt`: the
400 `sample_submission` ids are exactly the 400 `test.parquet` molecules.

`analog_testq_presence2.py` extends that to all 400: every test spectrum has an exact train copy, and for
**380 of 400** the copied structure is itself a row of the ±10 ppm tier. Restricted to `[M+H]+` (325) and
`[M-H]-` (59) — the only adducts the cell scores — it is **380/384 = 99.0 %**; the 16 `[M+Na]+`,
`[M+NH4]+`, `[M+CH2O2-H]-` molecules score 0/16 because their neutral mass is not precursor ∓ 1.00728 and
the cell drops them, as it drops them on the bench too.

Why this is not a deployment measurement:

- On this file the top anchor is the query's **own** spectrum (cosine 1.0) and, in 99 % of the scorable
  cases, the query's **own** structure is in the tier: `cos⁴·Tanimoto = 1.0` at tier rank 1, inserted at
  output rank 2. That is exactly what the 3-molecule local run did (§5, 3/3 identity anchors). The bench
  removed that spectrum on purpose; the visible test file cannot, because it *is* train.
- The board's 0.514 does not settle it. `nnet` already scores `cos⁴·Tanimoto` between each query and the
  library structures of the **25 listed** candidates; if identity anchors were common *within those 25*, the
  board would be higher. So the board bounds what the candidate list can reach, not whether the hidden
  query's own spectrum exists in `train.parquet`.
- If the hidden `test.parquet` is built the same way as this local one, the same identity channel is
  available there and the patch is a **lookup**, not analogue voting — with an effect far above +0.0775.
  Nothing in the local files can distinguish the two cases. That ambiguity is the largest single risk in
  this report, and it cuts both ways: identity makes the patch stronger if the overlap is real, and it
  makes the bench's +0.0775 the honest number if it is not.

What it does establish: each test compound sits inside a **dense, structurally diverse** neighbourhood —
a median of 12 distinct keys at cosine ≥ 0.85 with mean pairwise Tanimoto 0.375 and no duplicate structure.
The fuel the channel burns exists in this population. It cannot size the hidden set's bucket.

High-cosine neighbours do not destroy the channel: among the 35/100 bench molecules whose top-1 neighbour
has cosine ≥ 0.95 (the twin regime), analogue top-5 is still 69 %.

## 8. What would falsify this

- **A sparser hidden analogue population.** The visible test shows dense neighbourhoods (§7) but is a
  train carve-out; the hidden truth may be an extract compound with fewer series-mates. This is the
  largest risk and it is not measurable with the assets here.
- **Which regime the board is in.** If the hidden `test.parquet` rows also exist in `train.parquet` (as the
  local copy does, 400/400), the channel is an identity lookup and the gain is not the +0.0775 measured
  here. Both regimes are plausible from the local files alone; the cell is correct and fail-closed in
  either.
- **A different analogue chemistry.** Natural products have sparser series than synthetic patent
  compounds; the bench is CASMI class-3 timsTOF, so the mix should be similar, but it is 100 molecules.
- **The merge model.** +0.0775 assumes slots 2,4,6,8,10 are free and worth 1/(2r). `absent.md` flagged
  that this is arithmetic, not a measurement on the SIM. This channel is the first whose measured tier
  ranks are good enough for the assumption to matter.
- **The `cos⁴` weighting** costs 0.004 on this bench; if the hidden neighbour list is noisier than the
  bench's, linear `cos` may be better. The cell keeps `cos⁴` to match the notebook's other stages.

## 9. Board context (12-03)

The board says stronger ICE/GL mixing hurts (0.509/0.509/0.510 vs 0.514), `vt2` 0.504, `parent512` 0.514,
NLC 0.514, prior `1/(i+2)` 0.513. Nothing here claims a promotion on a board analogy: the analogue
channel is a *new signal* on the tier, not a re-weighting of the existing ones, and its evidence is the
leak-free `big_depth` instrument, not the board.

## 10. Files

| file | content |
|---|---|
| `analog_neighbors.py` / `work/analog_neighbors.parquet` | ideal retrieval: 100 queries × 60 group-excluded neighbours, 503 s |
| `analog_leakaudit.py` / `work/analog_leakaudit.txt` | Tanimoto(truth, neighbour): 0/6,000 > 0.95 |
| `analog_identity.py` / `work/analog_identity.{txt,parquet}` | constitution audit: 0/6,000 identical (SMILES + InChI) |
| `analog_bench.py` / `work/analog_bench.json` | tier score, analogue score, fusion ladder, 348 s / 8 workers; base ranks identical to `big_depth_bench.json` |
| `analog_stats.py` / `work/analog_stats.txt` | arm table, bootstrap CIs, rescue/break, buckets |
| `analog_buckets.py`, `analog_margin.py`, `analog_verify.py`, `analog_extra.py` | bucket split, score density / 5-slot margin, window + cosine-gate numbers |
| `analog_testq.py` / `work/analog_testq.{txt,parquet}` | §7: analogue density on 80 visible test molecules (NOT CLEAN) |
| `analog_deployed.py` / `work/analog_deployed_{neighbors.parquet,txt}` | deployed-choices retrieval: notebook consensus library, 2 adducts, 225 s + 20 s |
| `analog_deployed_score.py` / `work/analog_deployed_w{1,4}.json` | deployed bench at linear and `cos⁴` weights |
| `analog_deployed_summary.py`, `analog_ci.py` | §4 tables and CIs |
| `analog_cell.py`, `build_analog_nb.py`, `casmi26-p514-kz.analog.ipynb` | the patch, its builder, the patched notebook (1,018,394 bytes) |
| `analog_local_test.py` / `work/analog_local_test.txt` | 3-molecule local run of the cell |
| `analog_merge_test.py`, `analog_guard_test.py` / `work/analog_guard_test.txt` | merge arithmetic; session guard, missing asset, missing submission: submission unchanged |
| `analog_testq_presence2.py` / `work/analog_testq_presence2.txt` | §7: exact train copy per test molecule + InChIKey-14 presence in its tier |

## 11. Summary

1. Analogue voting on the deep PubChem tier, ideal retrieval: truth median rank **622 → 2**; top-5 on **60/100**.
2. Ideal 5-slot gain **+0.0877 [+0.0661, +0.0996]**; fused with the tier score +0.0907.
3. **Deployed** (notebook consensus library, `[M+H]+`/`[M-H]-`, `cos⁴`): median **4**, top-5 **59/100**,
   gain **+0.0775**, paired Δ +0.2049 [+0.1617, +0.2499], **56 rescued / 1 broken**.
4. Deployed coverage: 91/100 have a usable adduct spectrum, 82/100 five neighbours; top-1 cosine median 0.863.
5. **CLEAN by group exclusion**, not detraining: 0/6,000 neighbours share a constitution with the truth.
6. It is a close-analogue lookup, not a prior: **0 gain** on the 17 queries with no analogue below 0.30.
7. 61/100 have a distinct analogue ≥ 0.45; median 0.512; failures are cosine-0.98 spectral isomers.
8. Visible test (NOT CLEAN): all 400 spectra are exact `train.parquet` copies; 380/400 molecules (99 % of
   the scorable `[M+H]+`/`[M-H]-` ones) have their own structure in the tier, so there the cell is an
   identity lookup; 80/80 top-1 cosine 1.0, median 12 keys ≥ 0.85, pairwise Tanimoto 0.375.
   Whether the hidden test behaves the same is **unmeasurable here** — the single largest risk.
9. `HANDOFF`'s 12 % parent retrieval is a *generation* use and does not bound this; `parent512`'s 58 %
   derivative→parent ≥0.5 is closer but still a different object.
10. Patch shipped: one 13 KB cell, 30 → 31 cells, **1,018,394 bytes** (30,182 headroom), fail-closed,
    session-guarded, ~45-60 min; needs the PubChem-tier dataset attached. **GO**.
