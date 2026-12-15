# CASMI26 research log: "graft" generator and consensus ranking (2026-11-09 to 2026-11-10)

This file is a complete, self-contained log of one research session. It is written so that another AI or person can
continue the work without the chat history. Every number below was measured in this session unless it is marked as
"earlier" (taken from `HANDOFF.md` / `research/RESEARCH_LEDGER_2026-11-08.md`) or "estimate" (reasoned, not measured).

Nothing in this log was tested on the Kaggle leaderboard. Nothing was pushed or submitted in this session.

---

## 1. Context

### 1.1 Competition
- Kaggle `enveda-CASMI26-molecule-id-mass-spectra`. Task: for each hidden test molecule, rank up to 25 SMILES from
  its MS/MS spectra. Metric: MRR@25. A guess is correct if its InChIKey first block matches after stereo removal and
  RDKit tautomer canonicalisation ("metric key").
- Hidden test: about 400 molecules, about 1,500 spectra, all Bruker timsTOF, 10 adducts. The public leaderboard uses
  about 130 molecules, so one molecule moved from "missing" to rank 1 is worth about +0.008. Standard error of a
  difference between two submissions is about 0.016.
- Code competition: notebook, internet off, 9 h limit, 2x T4 GPU allowed. 5 submissions per UTC day, 2 final picks.
- Deadlines: team merge 2026-12-07, final 2026-12-14. One Kaggle account only (`ditygr`).
- Molecule classes: class 1 = reference spectra in the training library (about 16%, nearly solved); class 2 = known
  structure (PubChem / COCONUT) without spectra; class 3 = structure not previously described. The host stated that
  "many molecules" are class 3.

### 1.2 Where the project stands (earlier facts)
- Best public score of `ditygr`: **0.481** (`nn480-v2np`, ref 58122870) = public 0.480 "neural ensemble" notebook
  + `NP_W 0.12`.
- Leaderboard top on 2026-11-10: 0.540, 0.539, 0.534, 0.526, then 0.504.
- Rank-profile probes on the 0.481 lists (earlier): top-1 only = 0.440, top-5 only = 0.477, full 25 = 0.481, ranks
  26-50 of the pipeline = 0.000. Reading: about 44% of molecules are right at rank 1, about 10% sit at ranks 2-5,
  about 3% at ranks 6-25, and **about 40% are not in the list at all** and are not just below the cut.
- History of this project: offline gains have repeatedly failed to transfer to the leaderboard (GLACIER fine-tunes,
  retrained neural seeds, synthetic-spectra training, MIST, isomer rerankers). Treat every offline number as a hint.
- A submission `nn480-rrk` (ref 58169903, in-notebook LightGBM isomer reranker) was still PENDING more than 24 h
  after submission; it probably exceeded the run-time limit.

### 1.3 Diagnosis that motivated this session
The largest pot is the 40% of molecules that never appear in the lists. The probe at ranks 26-50 found nothing, so
deeper ranking cannot recover them. They need new candidate structures. The existing generator in the pipeline
(`casmi/derive.py`, hand-written rule vocabulary: sugars, acyls, methyl, hydroxyl ...) earned only 0.015 as a
"generated-only" probe (earlier).

---

## 2. The method: "graft"

### 2.1 Idea
A new natural product is usually a known natural product with one side group changed. So:
1. Find known "parent" structures whose spectra look like the query spectrum (analog search).
2. For each parent, swap ONE substituent so that the mass matches the query mass.
3. Rank the products by **consensus**: how many independent parents produce the same product.

### 2.2 Substituent library (`analysis/graft/build_sublib.py` -> `work/graft/sublib.parquet`)
- Source: pool natural products (`ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet`, `src >= 2`: COCONUT and
  other NP sources), every 3rd molecule (154,087 molecules), stereo removed.
- Every acyclic single bond between heavy atoms is cut once (RDKit `FragmentOnBonds`). Each side with <= 24 heavy
  atoms is stored as a substituent `*-R` with the context of the atom it was attached to (element + `a` aromatic /
  `r` ring / `c` chain, for example `Oc`, `Ca`, `Cr`). Count = number of molecules that show (R, context).
- Result: 92,893 (R, context) rows with count >= 2; 79,271 unique substituents. Build time 611 s on 5 processes.
- Columns: `sub` (SMILES with `*`), `ctx`, `n`, `mass` (exact mass of R without `*`), `nh`, `formula`.

### 2.3 Generator (`analysis/graft/graft.py`)
- `graft(smiles, delta, lib, tol, top_per_site=6, max_products=300)`: for every cut site of the parent (each acyclic
  single bond in both directions with the removed group R1 <= 24 heavy atoms, and each symmetry-unique atom that
  carries an H, where R1 = H) attach a library group R2 with `mass(R2) = mass(R1) + delta` (within `tol`), the same
  context, library count >= `cmin` (3). R2 may be H (pure removal). Score of a product = log10 of the library count
  (`gscore`). Products are de-duplicated by canonical SMILES.
- `graft_iso(smiles, lib)`: for a parent with the target mass, MOVE one substituent to another atom that carries an
  H and where the library has seen that substituent.
- Sanity filter `_odd`: products with a geminal diol, peroxide, O-N, O-halogen, N-N or S-O single bond are dropped.
- Speed: about 60 ms per parent on one CPU core.
- `SubLib(path, cmin=3)` loads the library; `lib.cnt[(sub, ctx)]` gives counts.

### 2.4 Parents
- **Measured-library parents**: modified-cosine analog search of the query spectra against the training library
  (`analysis/siteloc/retrieve.py` logic: binned fragment + neutral-loss prefilter, top 300, exact modified cosine,
  same adduct, precursor difference <= 300 Da, best spectrum pair per structure). Library index:
  `work/siteloc/lib.npz` (1.07M spectra, 268,809 structures, built from `data/train.parquet`).
  For the bench: `work/genrank/parents_k20.parquet` (top 20, truth and its stereo / tautomer copies excluded).
- **Simulated-library parents** (new in this session, `analysis/graft/sim_parents.py`): the GLACIER-simulated
  [M+H]+ spectra of 334,895 COCONUT structures (left over from the earlier "synth" experiment,
  `work/synth_ds/synthA_part_*.parquet`, CE 20/40/60 merged per structure) are used as an analog-search library
  with the same modified-cosine search. A parent then needs no measured spectrum. Cache: `work/graft/simlib.npz`.

### 2.5 Product table in the genrank schema (`analysis/graft/gen_graft.py`)
- Per parent the graft list is cut to a cap that depends on the parent rank: parents 1-3: 15 products, 4-6: 10,
  7-20: 6 (`CAPS`). A parent with the target mass also gets `graft_iso`.
- Flags: `is_truth` and `in_pool` (product equals a structure in the +-10 ppm pool window) use an element-graph hash
  pre-filter, then the tautomer-canonical InChIKey14.
- Output columns: `mid`, `key`, `smiles`, `prank` (best parent rank), `p_modcos`, `tani_p`, `tani_pmax`,
  `n_parents`, `in_pool`, `is_truth`, `gscore`, `edit`.
- Mass tolerance `PPM = 5.0` (module constant).

### 2.6 Consensus rule (model-free, no neural network)
Over the top 6 parents: take the product with the largest `n_parents` (ties: parent score).
- If it is already in the candidate list: promote it (or do nothing).
- Else insert it: rank 1 if `n_parents >= 3` and `gscore >= 3` (stricter and better: `gscore >= 4`), else rank 2 if
  `n_parents >= 2`.
Class-1 molecules (library hit) must be skipped in a real run.

---

## 3. Benchmarks used

| Name | What | Size | Notes |
|---|---|---|---|
| hardbench `np` | `work/hardbench/bench_hard*.parquet`: holdout molecules of the sanpier scorer from public libraries (gnps, pluskal_ms2, spectraverse, riken, massbank, mona), truth + up to 60 same-mass pool rivals with features | 2,342 molecules (2,330 with parents) | Various instruments. Truths are library compounds. |
| hardbench `tims` | same, Enveda timsTOF synthetic screening compounds | 590 | Synthetic, not natural products. |
| genrank pipeline | `analysis/genrank/{gen,feat,evaluate}.py` (written by a parallel session): scenario R = truth removed from the pool list + generated products; scenario P = full pool list + generated products; LightGBM lambdarank scorer (two neural models, RR8 fragment features, mass, analog features); dev folds 0-1, test folds 2-4 (1,424 molecules); net = 0.4 x dR + 0.6 x dP (`W_ABS = 0.40` = assumed class-3 share) | | Used unchanged, with a `--tag`. |
| Enveda panel | the 250 `enveda-np-examples` molecules in `data/train.parquet` (1,184 spectra): Enveda natural products on timsTOF = the most test-like data available | 250 | Known, popular NPs. Each treated as hidden; all 250 removed from the measured library. |
| v62 sim ranks | `work/out_v62-sim*/sim_ranks.csv`: rank of the truth in an old full-pipeline simulation for 119 of the panel molecules | 119 | Old pipeline, known to be leaky; used only to condition on the pipeline rank. |

---

## 4. Experiments and results (in order)

### E1. Reach of graft vs the old rule generator (truth hidden, measured parents)
Script `analysis/graft/reach.py`. "Reach" = the truth is among the generated products of at least one parent.

| Set | Parents | graft | derive (old rules, 2 steps) | either |
|---|---|---|---|---|
| np, 2,330 mols | 1 | 0.306 | 0.148 | 0.331 |
| np, 2,330 mols | 3 | **0.406** | 0.239 | 0.434 |
| tims, 590 mols | 3 | **0.314** | 0.076 | 0.317 |

- Truth position inside the graft list of its parent (library-count order): median 3, 56% in the top 3, 77% in the
  top 10.
- Reach by best parent Tanimoto to the truth (np, 3 parents, 300-mol sample): <0.3: 0.03 | 0.3-0.5: 0.28 |
  0.5-0.7: 0.53 | 0.7-0.85: 0.68 | >0.85: 0.84. The generator is not the limit; the parent is.
- By library (300 sample, graft / derive): gnps 0.44/0.24, massbank 0.46/0.24, mona 0.41/0.34, spectraverse
  0.48/0.43, pluskal_ms2 0.27/0.11, riken 0.07/0.10.

### E2. Own-list parents (our own top wrong same-mass candidates) + `graft_iso`
`reach.py --source pool --iso --kmax 5` on 591 np molecules: reach graft 0.315 (derive 0.151); union with measured
parents (3) 0.524 on 588 molecules. But about 450 products per molecule and the truth sits deep in the list
(median position 81). Not used further.

### E3. 20 parents, genrank schema
`gen_graft.py` on 2,330 np molecules: truth generated uncapped 0.522, under caps 0.467 (181,145 products, 79 per
molecule). Old rules (genrank `products.parquet`): 0.319 on the test folds with 144 products per molecule. Union of
both generators: 0.512 of 2,330.
Key statistic: a TRUE product is produced by 4.29 parents on average (median 2); a wrong product by 1.22.
Library score of the truth product: median `gscore` 4.07 vs 1.60 for wrong products.

### E4. Ranking test with the genrank judge (test folds, 1,424 molecules, k = 20 parents)

| Generator / scorer | Truth generated | Ungated top-1 / top-3 (scenario R) | Best gated net (0.4 dR + 0.6 dP) [95% CI] |
|---|---|---|---|
| derive, genrank scorer | 0.319 | 0.108 / 0.167 | +0.014 [+0.008, +0.020] |
| graft, same scorer | 0.454 | 0.160 / 0.272 | +0.028 [+0.022, +0.035] (dR +0.093, dP -0.015) |
| graft + generator features (`analysis/graft/evaluate_graft.py`: `n_parents`, `gscore`, `p_modcos`, `prank`, `tani_p`) | 0.454 | 0.181 / 0.290 | **+0.080 [+0.071, +0.088]**, no gate needed (dR +0.241, dP -0.028, false rank-1 in P 5.9%) |

Ablation (k20, all products inserted, no gate): no generator features -0.010 (dR 0.217, dP -0.162); + `n_parents`
+0.067; + `gscore` +0.059; + `p_modcos`, `prank` +0.053; + `tani_p` +0.052; + `n_parents` + `gscore` **+0.083**
(dR 0.248, dP -0.026); all five +0.080.
dR by library (all five): spectraverse 0.33, gnps 0.29, massbank 0.25, pluskal_ms2 0.22, mona 0.19, riken 0.10.
dR by best parent Tanimoto: <0.3 0.02 | 0.3-0.5 0.10 | 0.5-0.7 0.28 | 0.7-0.85 0.41 | >0.85 0.48.
dR by top-1 parent modified cosine: <0.6 0.06 | 0.6-0.8 0.14 | 0.8-0.9 0.23 | 0.9-0.95 0.27 | >0.95 0.40.

### E5. Model-free rules (bench, pool order = strong bench baseline `A`, base MRR 0.718)
- Insert the top consensus product (n_parents >= 2, neural z >= 0) at rank 2 only: net +0.028 (dR 0.094, dP -0.017).
- Two-tier with neural z gate: rank 1 if n_parents >= 4 and gscore >= 3, else rank 2: net +0.040 (dR 0.136,
  dP -0.024).
- Neural-free rule of section 2.6 with promotion of in-list products (6 parents; thresholds tuned on dev folds):
  test net **+0.040 [+0.032, +0.049]** (dR +0.125, dP -0.016; rank-1 inserts on 17% of molecules, rank-2 on 55%).
  At an assumed class-3 share of 0.3 / 0.2 / 0.1 the net is +0.026 / +0.012 / -0.002. Rank-2-only variant +0.024.
- Consensus as a re-ranker of existing pool candidates only (class-2 use): best about +0.015 [+0.003, +0.025].
  46.5% of truth pool rows are generated by some parent vs 4.8% of non-truth rows.

### E6. Parent ceiling and cross-mass retrieval (bench np)
`analysis/graft/pool_parents.py`, `frag_parents.py`, `sim_parents.py`. "Best parent" = maximum Morgan Tanimoto to
the truth among the top-k parents.

| Parent source | Best parent >= 0.7 (k = 20) | Notes |
|---|---|---|
| ORACLE: nearest pool structures by Tanimoto | 0.74 (>= 0.5: 0.95) | A close known analog exists for most molecules. |
| Measured-library modified cosine | 0.39 | Current method. |
| Simulated-library modified cosine | 0.21 | 1,938 of 2,342 molecules have an [M+H]+ query. |
| Measured + simulated | 0.46 | |
| sanpier two-tower model score over the whole pool, +-300 Da | 0.12 | CLOSED. |
| sanpier predicted fingerprint, soft Tanimoto | 0.02 (within 60 Da: 0.04) | CLOSED. |
| In-silico fragment / neutral-loss matching on `pool_frag_mass.npy` (IDF weights, 4 normalisations) | 0.01-0.04 | CLOSED. |

Graft reach with ORACLE parents (`work/genrank/*_gor.parquet`): 1 parent 0.696 uncapped / 0.592 capped; 20 parents
**0.813 / 0.770**. So 81% of bench truths are ONE substituent swap away from a known pool structure.
Graft reach under caps by parent source: measured 0.465, simulated 0.292 (0.353 of molecules with [M+H]+), union
**0.529**, plus old rules 0.562. Consensus also holds for simulated parents (truth 5.1 parents vs 1.27).

### E7. Enveda panel (250 Enveda timsTOF natural products, each hidden)
`analysis/graft/panel_test.py` -> `work/graft/panel_report.json`, `panel_products_*.parquet`.
Target mass = exact mass of the truth, 5 ppm.

| Parents | Best parent >= 0.7 | Reach capped (k20) | Top consensus product = truth | Truth n_parents (wrong: 1.25) |
|---|---|---|---|---|
| measured, all 250 examples removed ("hidden") | 0.464 | 0.624 | 0.228 | 4.5 |
| measured, only the truth removed ("sibling") | 0.488 | 0.648 | 0.256 | 4.5 |
| simulated library | 0.428 | 0.520 | 0.272 | 6.7 |
| union (10 measured + 10 simulated) | 0.564 | **0.688** | **0.312** | 5.2 |

Rank-1 rule on the top consensus product (union parents, 6 parents), shares of all 250 molecules:

| Rule | Right at rank 1 | Wrong NEW structure | Wrong structure already in the pool |
|---|---|---|---|
| n_parents >= 3, gscore >= 3 | 0.228 | 0.024 | 0.044 |
| **n_parents >= 3, gscore >= 4** | **0.212** | **0.008** | **0.024** |
| n_parents >= 4, gscore >= 4 | 0.172 | 0.008 | 0.016 |
| n_parents >= 6, gscore >= 4 | 0.128 | 0.000 | 0.008 |

Truth among the top-3 consensus products: 0.424.

Conditioned on the old full-pipeline rank of the truth (119 molecules; rule n_parents >= 3, gscore >= 4):
- truth at pipeline rank 1 (n 53): consensus top product is the truth for 32%, wrong 0%;
- truth at pipeline ranks 2-5 (n 62): truth 21%, wrong 3.2%.
So the same rule also PROMOTES class-2 truths from ranks 2-5 to rank 1.

Siblings: 42.4% of the 250 examples are one graft swap away from ANOTHER example (19% have another example with
Tanimoto >= 0.7), but keeping the other examples' timsTOF spectra as parents adds only +2 points of reach
("sibling" vs "hidden"). The libraries already supply those parents.

### E8. Deploy-fidelity and novelty stress (Enveda panel, union parents, rule n_parents >= 3 and gscore >= 4)
`analysis/graft/panel_test2.py` -> `work/graft/panel2_report.json`.
Precursor-derived neutral mass error vs exact mass: median +1.8 ppm, 5%-95% range -0.9 to +4.8 ppm; 5.2% of
molecules beyond 5 ppm, none beyond 10 ppm.

| Variant | Reach capped | Right at rank 1 | Wrong new | Wrong in-pool | Truth in top 3 |
|---|---|---|---|---|---|
| exact mass, 5 ppm (reference) | 0.688 | 0.212 | 0.008 | 0.024 | 0.424 |
| precursor-derived mass, 5 ppm | 0.652 | 0.208 | 0.008 | 0.016 | 0.404 |
| precursor-derived mass, 10 ppm | 0.688 | 0.212 | 0.004 | 0.024 | 0.420 |
| novelty: parents with Tanimoto >= 0.85 to the truth removed | 0.652 | 0.192 | 0.008 | 0.032 | 0.384 |
| novelty: parents >= 0.70 removed | 0.524 | 0.112 | 0.012 | 0.040 | 0.268 |
| novelty: parents >= 0.55 removed | 0.336 | 0.044 | 0.020 | 0.040 | 0.168 |

Reading: the real-run mass costs almost nothing (use 10 ppm). Graft degrades slowly with novelty: it still puts the
truth at rank 1 for 11% of molecules when no known structure is closer than Tanimoto 0.70; below 0.55 the rule
breaks even (4% right vs 6% wrong).

### E9. Public notebook scan (2026-11-10)
- Public notebooks now show 0.487-0.488: `alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer` (= guhongbin
  v589 + public kernel `popwenman/casmi26-scorer-train-v80` + external-library rank-1 overlay TAU 0.80 + timsTOF
  mass prior + RR8 isomer reranker), `avazaku/casmi26-evidence-lab` (states a MEASURED 0.487, submission 58177835,
  reproduced from guhongbin's source), `heliosli/casmi26-0-488`, `zz3t3rn41/casmi26-peaks-to-structures-v2`,
  `pablodiegoo/enveda-casmi26-starter-notebook`. `ozertuu/0-500-casmi26-dual-neural-physical-isomer` claims
  "0.500+" in its title but sorts below 0.487 in the score-ordered listing.
- All six are pulled to `ref_notebooks/<author>_<slug>/`. None was run.
- Earlier fact to keep in mind: the same family (`p482`) scored only 0.461 on `ditygr` (page: 0.482).

---

## 5. Closed ideas (negative results from this session)

| Idea | Result | Verdict |
|---|---|---|
| COCONUT 2026-10 "new keys" as a time-split of novel NPs | Only 98 of the 5,231 new keys have mass 150-1200 Da; the rest are > 1500 Da (the pool is cut by mass) | No time-split available |
| Neural two-tower score as a cross-mass parent retriever | best parent >= 0.7 for 12% (k20) | Closed |
| Predicted-fingerprint (sanpier `fp_head`) nearest neighbours | 2-4% | Closed |
| In-silico fragment / neutral-loss matching over all pool structures | 1-4% | Closed |
| Inserting generated products ranked by the spectral scorer alone (no consensus features) | net -0.010, dP -0.16 | Hurts |
| Consensus as a class-2 re-ranker only | about +0.015 [+0.003, +0.025] | Small |
| Test-set siblings as parents | +2 points of reach on the Enveda panel | Small |
| Own-list same-mass parents + move-a-group isomers | reach 0.315 but about 450 products per molecule, truth deep | Not usable as is |

---

## 6. Judgement of ideas (estimates, not measurements)

Estimate of the leaderboard effect of graft + consensus rule (union parents, rule n_parents >= 3 and gscore >= 4):
`gain ~ 0.012 (promotion of class-2 truths at ranks 2-5) + c x 0.21 x d`, where `c` = class-3 share of the hidden
test (unknown; probes suggest up to 0.4) and `d` = novelty discount (E8 suggests 0.5-0.9 if the nearest known analog
has Tanimoto 0.70-0.85). With c = 0.3 and d = 0.5: about **+0.04**. Plausible range +0.015 to +0.08.

| Idea | Verdict | Estimate | Reason |
|---|---|---|---|
| Public 0.487 notebook as the base | boost | +0.004 to +0.006 | Reproduced on a third account. Risk: the `p482` relative lost on `ditygr`. |
| Graft + consensus rule | boost | +0.02 to +0.05 | E4, E5, E7, E8. Works on Enveda timsTOF data and also promotes ranks 2-5. |
| Simulated library as second parent source | boost (part of graft) | reach +6 points (bench), +6 points (Enveda) | E6, E7. On Enveda data it is almost as good as measured spectra. |
| Strict rule `gscore >= 4` | keep | halves wrong inserts | E7. |
| LightGBM scorer with consensus features | boost, later | bench +0.080 vs rule +0.040 | Run-time risk (the `nn480-rrk` submission is stuck). |
| Neutral-loss check of the grafted group | small boost | +0.001 to +0.003 | Not tested. |
| Retriever trained for cross-mass analogs | maybe | could move reach 0.53 -> up to 0.77 | Large measured ceiling (E6); needs GPU; retrained models failed on the LB before. |
| Scorer trained on graft-made hard negatives | maybe | +0.003 | Not tested; high GPU cost. |
| Virtual library of all one-swap molecules | no | | Thousands of near-identical rivals; consensus needs spectrum-chosen parents. |
| Two-edit graft | no | | Products multiply; consensus dilutes. Not tested. |
| De novo model agreement | no | | MIST / MS-GPT part lost on the LB earlier. Not tested. |
| Free tickets in slots 6-25 | no | about +0.003 | Too small to see. |

---

## 7. Open questions and caveats

1. **No leaderboard evidence.** Every number is offline. The project's offline benches have mispredicted the LB
   many times, mostly for re-scorers. Graft is a different kind of change (new candidates), and it was checked on
   the Enveda panel, but this is still unproven.
2. **Class-3 share is unknown.** The estimate needs it. A "graft-only" probe submission (only graft products in
   the lists) would measure the class-3 yield directly.
3. **Novelty.** The Enveda panel molecules are known, popular NPs. E8 shows the decay with novelty but the true
   nearest-analog distribution of the hidden class-3 molecules is unknown.
4. **Scenario P harm on the current pipeline is not measured.** E7 conditions on an OLD pipeline's ranks (119
   molecules). The current 0.481 pipeline has more truths at rank 1, so wrong rank-1 inserts cost more per event;
   the measured wrong-insert rate is 0.8% new + 2.4% in-pool of molecules.
5. **Class 1.** Molecules with a library hit must be skipped (their top parent is the truth itself). Not simulated.
6. **Adducts.** The simulated library has [M+H]+ only. 40 of the 250 panel molecules had no [M+H]+ query.
7. **Substituent library** was mined from the pool, which contains the bench truths. A substituent needs count >= 3
   in a 1-in-3 sample, so one molecule cannot create its own entry; the leak is negligible but not zero.
8. **Run-time in a notebook** (not built): parent retrieval needs the training-library index (about 5 min to build
   from `train.parquet`, about 0.5 s per molecule to search), the simulated library (335k spectra, a dataset of
   about 100 MB), graft about 1.5 s per molecule for 20 parents. No neural model is needed for the rule.
9. Hook for a real run: `casmi/engine.py` `generate()` calls `derive.derive(psmi, delta, ...)` per parent (line 185
   of `ext/ahmedberatozer__casmi26-v4b-models/code/casmi/engine.py`); the consensus rule needs its own cell because
   the engine does not count parents per product.

---

## 8. File index

Code (all in `analysis/graft/`):
- `build_sublib.py` - substituent library.
- `graft.py` - generator (`SubLib`, `graft`, `graft_iso`).
- `reach.py` - reach test vs `derive` (E1, E2).
- `gen_graft.py` - products in the genrank schema (E3, E6); `--parents`, `--tag`.
- `evaluate_graft.py` - genrank `evaluate.py` + generator features (E4).
- `pool_parents.py` - oracle / neural / predicted-fingerprint parents over the whole pool (E6).
- `frag_parents.py` - in-silico fragment matching parents (E6, closed).
- `sim_parents.py` - simulated-library parents (E6).
- `panel_test.py`, `panel_test2.py` - Enveda panel tests (E7, E8).
Scratch scripts (ablation and rule grids of E4 / E5; not in the repository): `ablate.py`, `rule.py`, `rule2.py`,
`cons2.py` in the session scratchpad
`C:\Users\adity\AppData\Local\Temp\claude\61480f565c2418a6\0be9de94-bdda-469a-9a6a-1f039dec5c69\scratchpad\`.

Data and results:
- `work/graft/sublib.parquet`, `simlib.npz`, `pool_morgan2048.npy` (packed Morgan r2 2048 of the 710,701 pool rows).
- `work/graft/reach_*.parquet|log`, `products_*.parquet`, `parents_pool_{nn,oracle,fp,fpnear}.parquet`,
  `parents_frag_*.parquet`, `parents_sim.parquet`, `permol_k20_all5.parquet`.
- `work/graft/panel_report.json`, `panel_products_{hidden,sibling,sim,union}.parquet`, `panel2_report.json`,
  `panel2_products_*.parquet`, logs `panel_test.log`, `panel_test2.log`.
- `work/genrank/{products,funnel_mol,cands,report}_graft*.{parquet,json}` (tags `_graft`, `_graftx`, `_gor`,
  `_gsim`); the untagged files are the old-rule baseline of the parallel session.
- Pulled public notebooks: `ref_notebooks/{alexchilton_casmi26-lb-0-487-...,avazaku_casmi26-evidence-lab,
  heliosli_casmi26-0-488,ozertuu_0-500-...,pablodiegoo_enveda-...,zz3t3rn41_casmi26-peaks-to-structures-v2}`.
- Project history: `HANDOFF.md` (search "GRAFT GENERATOR", "PARENT-RETRIEVAL STUDY", "ENVEDA PANEL TEST"),
  `research/RESEARCH_LEDGER_2026-11-08.md`, `EXPERIMENTS.md`.

---

## 9. How to reproduce

Environment: Windows 11, 16 cores, 16 GB RAM (often only 1-3 GB free; run one heavy job at a time).
Python: `work/fiora_venv/Scripts/python.exe` (RDKit 2026.09.1, pandas, numba, torch) for everything except
LightGBM steps, which use the system Python 3.11 (`py -3.11`). Always pass `-I -X utf8`.

```bash
cd C:/Users/adity/Downloads/Enveda
PY=work/fiora_venv/Scripts/python.exe
$PY -I -X utf8 analysis/graft/build_sublib.py --procs 5 --n 154000        # 10 min
$PY -I -X utf8 analysis/graft/reach.py --n 0 --procs 5 --tag _k3_np        # E1, 6 min
$PY -I -X utf8 analysis/graft/gen_graft.py --procs 12                      # E3, 9 min -> work/genrank/*_graft
$PY -I -X utf8 analysis/genrank/feat.py --procs 13 --tag _graft            # 33 min, needs ~2 GB RAM
py -3.11 -I -X utf8 analysis/genrank/evaluate.py _graft                    # E4 row 2
py -3.11 -I -X utf8 analysis/graft/evaluate_graft.py _graft                # E4 row 3
$PY -I -X utf8 analysis/graft/pool_parents.py --procs 6                    # E6, 5 min
$PY -I -X utf8 analysis/graft/sim_parents.py                               # E6, 4 min (first run builds simlib)
$PY -I -X utf8 analysis/graft/gen_graft.py --parents work/graft/parents_sim.parquet --tag _gsim
$PY -I -X utf8 analysis/graft/panel_test.py --procs 10                     # E7, 13 min
$PY -I -X utf8 analysis/graft/panel_test2.py --procs 10                    # E8, 16 min
```

---

## 10. Suggested next research steps (not done)

1. Measure scenario-P harm on the CURRENT pipeline's lists (needs the 0.481 notebook's lists for molecules with
   known truth, for example a local run on the Enveda panel molecules).
2. A leaderboard probe with only graft products in the lists = direct measurement of the class-3 yield.
3. Train a cross-mass analog retriever (positives = Tanimoto neighbours at other masses) and re-run E6.
4. Extend the simulated library to [M+Na]+, negative mode and the COCONUT structures that failed simulation.
5. Test the neutral-loss check of the grafted group as a filter for wrong rank-1 inserts.
6. Combine consensus across the three parent sources (measured, simulated, own-list) in one count.
