# AN-XAUDIT — is engine-1 memorising the SIM bench?

**Verdict: YES — the leak is real, total, and it is the ranker. All 348 an_xmodel SIM-bench truths are
train.parquet structures: 348/348 carry spectra in the very cache fpnet_full1 trained on, 348/348 sit in the
candidate pool with precomputed fingerprints, and the public ranker behind `v_rank` was trained on
simulations of these same molecules (the repo's own recorded v66 conclusion). The "engine-1 is right 87 %
on disagreement" headline collapses to **0.63–0.69 on the one leak-free bench that has engine-1 ranks**
(the v69-fair clean sim, n=234), where the same frozen rule still fires (40 rows) and still wins
(20W/9L, **ΔMRR +0.0104 [+0.0027, +0.0183]**) — but at ~57 % of the claimed size, with a test-half CI that
crosses zero (+0.0085 [−0.0026, +0.0197]), 2.7× the loss rate (9/40 vs 4/48 fired), and a break-even
transfer share of **34 %** of the win mass (was 8 %). Downgrade an_xmodel's GO: the +0.0181 is a
memorised-bench upper bound, not an estimate. The honest board expectation is **≈0** (zero-transfer floor
−0.005, full-transfer ceiling +0.010), and the burden of proof the original report did not carry.**

The one number to remember: on the *same 119 np molecules, same FPNet A bank, same pool*, swapping only the
ranker (public `ranker_v4b` → np-free `newranker_npfree`) drops engine-1's top-1 from 0.866 to 0.672 and the
rule's arm value from +0.0101 to +0.0060 [−0.0049, +0.0174]. That is the leak, measured.

---

## Defaults rejected

The three approaches most people would try first, per the antialgorithm pre-registration:

1. **Percentage deflation — count the overlap, multiply the +0.0181 by the unseen share.** Rejected: it is
   arithmetic without a mechanism. Here it would also return exactly 0 (overlap = 100 %), which the clean
   bench then falsifies — the rule is worth +0.010 on molecules the models never trained on. Deflation by
   share cannot distinguish "memorised" from "legitimately easy", which is the whole question.
2. **Treat `src == 'np'` as the unseen subset of the v66 bench** (FPNet A never saw the np-examples, so
   rerun the rule on those 119 rows and call it clean). Rejected because it is false for this pipeline: in
   the v66 runs the memorising component is the *ranker* (`ranker_v4b`, trained on the author's sims) and
   the pool fingerprints, and both saw np. Measured: the v66 np rows score conditional 0.800 / top-1 0.866
   while the same molecules under the np-free ranker score 0.691 / 0.672. The unseen set must be defined
   against the models that produced `v_rank` in the run being measured — for v66 that is all 348.
3. **Rebuild a leak-free sim from scratch** (retrain engine-1's models, rerun the pipeline, days of GPU).
   Rejected: the repo already built that artifact on 2026-10-19/20 — `work/out_v69-fair0..2`, the "Phase 1
   fair sims" (FPNet A + `newranker_npfree` + megayak leak-free engine-2, every np identity held out,
   `DUMP_ROWS=1`). It carries `v_rank` per candidate. Measuring an existing instrument beats re-deriving it.

Checks on what I did use: the overlap table could not fit another project (it is keyed to this
competition's train.parquet and checkpoint names); the clean-bench choice is forced (only one bench in the
repo has per-family ranks behind models that held the bench identities out — I verified the alternatives
are all train-structure truths, §4); and the controlled-intersection read (same molecules, swap the ranker)
is only possible because v66 and v69-fair share the np source, the shard machinery, and the config-S knobs.

Reading defaults also rejected: "the GO was fraud, retract everything" (false — the rule survives clean at
half strength), and "hardbench is the sanpier holdout, use it" (its 2,932/2,932 truths are train structures,
§4).

---

## 1. What engine-1 is, and what each part trained on

Engine-1 = the frozen 0.465 pipeline's own 25-list (its pre-RRF `submission.csv`), embedded byte-for-byte as
`FROZEN_B64` in p514-kz and every top notebook (same sha; HANDOFF 1627). Decoded to
`analysis/deepseek/work/an_xaudit_frozen_0465.ipynb`; the engine is cells 26 (config), 36 (library/pool),
37 (models), 39 (base lists):

| component | file (dataset) | training data | the 348 bench truths inside it? |
|---|---|---|---|
| FPNet bank, board default | `fpnet_full1.pt` (`ahmedberatozer/casmi26-fpnet-full1`) | train.parquet spectra (2,539,608 rows / 275,810 structures) | **348/348** — every truth has ≥1 spectrum row in the spec cache |
| FPNet A (bank in every SIM run, `ENG1_BANK='A'`) | `fpnet_0.pt` ≡ `fe_A.pt` (v4b, sha `edccf479…`) | train.parquet spectra *minus* the enveda-np-examples identities (`nb_src` v62/v69: "never saw the np-examples") | 229/348 (e180 175 + lib 54); np 119 held out |
| model-view features | `fe_A/fe_B/fe_D.pt` (v4b) | same families; fe_D is the "best single honest feature" (0.602 on np class-2) | partial, by the same split |
| **the ranker** | `ranker_v4b.pkl` (v4b; LightGBM, 160 features, 4×500 boosters) | the author's own v1-engine simulation ("a ranker retrained on the v1-engine simulation sim1x", frozen cell 26 header); molecule list unpublished | **all, per measurement** — see below |
| pool fingerprints | `pool_fp.npy` / `train_fp_sel.npy` (`casmi26-v2-pool`) | the author's pipeline over train.parquet | **348/348** — every truth is a pool member with a precomputed fingerprint |
| spectral library at runtime | `build_spec_cache(train.parquet)` (cell 36) | — but in SIM mode the truths' own spectra are removed (class-2) | 0/348 at runtime — the one clean channel |

The ranker is the memoriser, and the repo already proved it to itself on 2026-10-19: v66's `SIM_DETRAIN=1`
removed the 620 hidden-structure pool rows and changed nothing (final sim MRR 0.7294 = v65; old ranker on
np class-2 still 0.960), so EXPERIMENTS.md records: *"'orphan train structure' story was wrong; more likely
the old engine-1 ranker was trained on sims of these same molecules (memorised)."* Independent confirmation
from outside the repo: megayak's README measured the public model at 0.76–0.82 on the six public query sets
vs 0.52–0.62 for its own retrain with all 3,150 simulation structures held out — *"because it had seen
those structures"* (`ext/megayak__casmi26-simulated-ranker-rows/README.md`).

## 2. The overlap count (task 1)

Bench = the an_xmodel instrument, `work/out_v66-sim{0,1,2}` (348 molecules: np 119, e180 175, lib 54),
truths from `sim_truth.csv`, structures matched on InChIKey-14 against `work/cache/train_structs.parquet`
(the pool's train-structure table, derived from train.parquet) and the spec cache:

- **348/348 truths are train.parquet structures** (in `train_structs.inchikey14`).
- **348/348 have ≥1 spectrum row in train.parquet** (matched to a `sid`) — i.e. they are in
  `fpnet_full1`'s training rows, and in FPNet A/B's rows for the 229 non-np truths.
- 348/348 are pool members with precomputed fingerprints; at sim runtime their spectra are removed from the
  library (0/348 via the runtime search channel).

So the v66 SIM bench contains **zero** molecules engine-1 could not have seen. The rerun the task asks for
is impossible on this bench by construction — which is itself the answer to "is the 87 % leaky": every row
that produced it was seen.

## 3. The leak-free rerun (task 2): v69-fair0..2, the clean sim

`work/out_v69-fair0..2` (3 shards, **234 np molecules**) ran the same frozen pipeline with
`ENG1_BANK='A'` (FPNet A — np held out) + `NEWRK_MODE=1, NEWRK_FILE='newranker_npfree.json'` (ranker
retrained on the v65 sim rows with every np row excluded) + `ENG2_FAIR=1` (megayak leak-free FPNets, no np
rows), `DUMP_ROWS=1`, config-S fusion knobs (verified in `kaggle/v69-fair0` cell 3). Both models behind
`v_rank` were built with the bench identities held out. This is the only bench in the repo with per-family
ranks behind unseen models.

De-memorisation is visible before touching the rule:

| | n | engine-1 top-1 | engine-1 list MRR | P(pick = truth \| disagree) | P(ship = truth \| disagree) |
|---|---|---|---|---|---|
| v66 (memorised) | 348 | 0.9138 | 0.94997 | **0.8675** | 0.0331 |
| v69-fair (clean) | 234 | 0.6325 | 0.76220 | **0.6348** | 0.1565 |
| ─ same 119 np mols, v66 ranker | 119 | 0.8655 | 0.92857 | 0.8000 | 0.0462 |
| ─ same 119 np mols, fair ranker | 119 | 0.6723 | 0.79327 | 0.6909 | 0.1273 |

The controlled pair (same molecules, same FPNet A, same pool; only the ranker changes) attributes roughly
+0.19 top-1 and +0.11 of conditional to the ranker's memorisation alone. What remains on the clean bench
(0.63–0.69 conditional vs megayak's fully-held-out single-channel 0.452) is the residual pool-fingerprint
plus popularity channel — see §5.

The frozen rule (`e1_ins2` — insert engine-1's rank-1 pick at rank 2 when it differs from the shipped
rank-1 and is not already there; rank 1 never moves, 25-set unchanged), applied exactly as
`an_xmodel_arms.py` defines it:

| bench | fired | W / L / T | ΔMRR@25 | 95 % paired CI |
|---|---|---|---|---|
| v66 all (memorised; an_xmodel's GO) | 48 | 36 / 4 / 8 | +0.01812 | +0.0117 … +0.0249 |
| **v69-fair all (clean)** | **40** | **20 / 9 / 11** | **+0.01040** | **+0.0027 … +0.0183** |
| fair fit half (md5 parity, n=107) | 17 | 8 / 2 / 7 | +0.01262 | +0.0023 … +0.0241 |
| fair test half (frozen, n=127) | 23 | 12 / 7 / 4 | +0.00853 | −0.0026 … +0.0197 |
| intersection 119: v66 ranker | 17 | 10 / 4 | +0.01008 | +0.0001 … +0.0203 |
| intersection 119: fair ranker | 19 | 9 / 6 | +0.00602 | −0.0049 … +0.0174 |

(The first row of that table re-derives an_xmodel.md's published numbers bit-exactly — 0.73734 ship MRR,
0.94997 engine-1 list MRR, 0.8675 conditional, 48 fired, +0.01812 [+0.0117, +0.0249] — so both benches were
measured by the same harness.)

Anatomy of the 40 clean fired rows: the pick sits at rank 3 on 24 (the win case, +1/6 when true), ranks 4–5
on 11, deeper or outside the 25 on 5. **Reverse risk tripled**: on 6/40 fired rows (15 %) today's rank 2 is the
truth and is not the pick itself — all 6 break (−1/6) — plus 3 diffuse demotions (−1/12); 9/40 = 22.5 % of
fired rows lose, vs 4/48 = 8.3 % on the memorised bench. Break-even transfer share: |losses|/wins =
1.25/3.68 = **34 %** of the clean win mass (an_xmodel quoted 8 % on the leaky bench). The win mass itself
is thinner because clean wins are mostly 3→2 moves, not the deep promotions the memorised bench produced.

Where the leaky +0.0181 lived (v66 by source): e180 +0.0182 (conditional 0.938, engine-1 list MRR **0.988**
— FPNet A trained on those spectra), lib +0.0355 (0.857), np +0.0101 (0.800, ranker-memorised). The
strongest arm rows were the most-seen molecules.

## 4. The other named benches cannot answer this

| bench | engine-1 ranks? | truths vs engine-1's training data |
|---|---|---|
| hardbench (`work/hardbench`, 2,932 sanpier-holdout mols) | `eng`/`eng_rank` per candidate, but a proxy capture, not the shipped `v_rank` | **2,932/2,932 truths are train structures** (`truth_smiles_train` all non-null) — engine-1's models saw them |
| isobench (1,475 mols) | `e1` score per candidate | **1,475/1,475 truths are train structures** (measured against `train_structs`) |
| r1bench (`work/r1bench`, 3,000 mols) | none — candidates are truth + picked rivals (truth-first order; blend.md §2 panel 2) | its own build script: *"the public pipeline's FPNet full1 / LightGBM boosters saw all of train (never score this bench with them)"* |
| v62/v65 sims | `v_rank` | same construction as v66 — train-structure truths, memorised |
| **v69-fair0..2** | **`v_rank` per candidate** | **the only clean one** (models hold out every bench identity; §3) |

## 5. Best honest estimate (task 3)

A leak-free bench with engine-1 ranks exists, so this is measured, not guessed — but it is an upper bound,
for three stacked reasons:

1. **Residual pool channel.** The fair runs left `SIM_DETRAIN=0`: the truths stay in the pool with
   precomputed fingerprints from the author's train.parquet-trained lineage. A fully de-leaked FPNet on np
   scores 0.452 single-channel (megayak's own retrain, all 3,150 structures held out); the fair engine-1
   sits at 0.633 top-1. Whatever that gap contains beyond popularity and legitimate features is a
   memorisation residue that inflates even the 0.63–0.69 conditional.
2. **No absent truths.** All 234 clean-bench truths are pool members; 38.8 % of board truths are absent
   entirely, where the rule can only lose or do nothing. The clean bench's 22.5 %-of-fired loss rate is the
   number that applies there.
3. **The clean sim is not a board judge.** Phase 1's own conclusion (EXPERIMENTS 2026-10-20): the fair sim
   "does NOT reproduce the LB — it prefers more GLACIER and less engine 2 everywhere". Its fused list still
   loses to engine-1's own list (0.621 vs 0.762), inverting the board probe (engine-1 alone 0.397 LB vs
   fused 0.461). So the disagreement *population* the rule monetises may itself be thinner on the board
   than on any sim.

Putting the measured clean numbers through an_xmodel §7's own projection logic: per-fired-row value
+0.00026 (vs +0.00038 memorised); firing ~17 % on clean present-truth rows; win mass +0.0157, loss mass
−0.0053 per bench; **break-even at 34 % of win mass transferring** — and the board has never shown that
kind of transfer for any re-scoring rule (strongbase §2-4, hardbench README, the task fact sheet). The
projection arithmetic itself changes sign: an_xmodel's "a third of the conditional transfers → +0.002 to
+0.004" was computed on the leaky masses (win:loss ≈ 12:1); on the clean masses (3:1) the same
one-third-transfer assumption nets **≈ 0.000** (0.0157/3 − 0.0053), and the zero-transfer downside is
≈ **−0.005**, three times the −0.0016 an_xmodel published, because the loss rows tripled. Honest
expectation: **≈0 at any transfer share the board has ever demonstrated; positive only above 34 %.**

Consequences for the an_xmodel deliverables:

- **`an_xmodel_cell.py` should not be deployed on the strength of an_xmodel.md.** If it ships at all, it
  ships as the same bounded which-rows bet with its break-even restated at 34 % and its SIM evidence
  re-labelled "memorised upper bound". Keeping `DUMP_ROWS=1` instrumentation is unaffected — it is how the
  board's own firing rate and conditional would ever get measured.
- The **87 %** and the **0.95-vs-0.75** figures should be cited henceforth as: on molecules engine-1's
  models memorised, engine-1's pick is right 87 % of the time on fusion disagreement; on molecules its
  models never saw, 63–69 %. Neither number is a board estimate.
- The composition claim (+0.0119 with merge+hedge) inherits the same deflation; its replay was internally
  valid but its input conditional was the memorised one.

What would change this verdict: a fair-sim variant with `SIM_DETRAIN=1` + megayak-style fully-held-out
fingerprints (isolating the pool channel), or a board-side DUMP_ROWS replay on a future submission that
measures the real firing rate and post-hoc conditional. Both are one-run jobs, not new training.

## 6. What this does not establish

- The board's firing rate, conditional, and loss profile — no board-side instrument exists; §5 is a
  projection with named inflators, not a measurement.
- Which part of the clean residual (0.63–0.69 vs the 0.45 single-channel floor) is pool fingerprints vs
  popularity vs legitimate multi-view signal — not separable from the shipped artifacts
  (`pool_fp.npy` provenance is the author's; whether its train-structure fingerprints were predicted from
  the truths' own spectra or derived from structures cannot be proven offline).
- The fair runs' engine-2 was swapped at the same time (`ENG2_FAIR`), so the *ship list* on the fair bench
  is not the board's ship list; the rule's firing set on the board will differ by an unmeasured amount.

## 7. Reproduce

```
py -3.14 -X utf8 analysis/deepseek/an_xaudit_frozen.py      # decode FROZEN_B64 from p514-kz, cell map
py -3.14 -X utf8 analysis/deepseek/an_xaudit_cells.py       # frozen cells 26/35/36/37/39 -> work/an_xaudit_cells.txt
py -3.14 -X utf8 analysis/deepseek/an_xaudit_overlap.py     # 348/348 train-structure overlap, per-src, e1 top-1
py -3.14 -X utf8 analysis/deepseek/an_xaudit_benches.py     # every rank_rows/parquet bench inventoried
py -3.14 -X utf8 analysis/deepseek/an_xaudit_altbench.py    # hardbench 2932/2932, r1bench warning, files
py -3.14 -X utf8 analysis/deepseek/an_xaudit_isobench.py    # isobench 1475/1475 train structures
py -3.14 -X utf8 analysis/deepseek/an_xaudit_rerun.py       # §2/§3 tables: v66 by src, v69-fair rerun, CI, intersection
```

Artifacts: `work/an_xaudit_overlap.json`, `work/an_xaudit_benches.json`, `work/an_xaudit_rerun.json`,
`work/an_xaudit_frozen_0465.ipynb`, `work/an_xaudit_cells.txt`. Files written only under
`analysis/deepseek/`. No Kaggle, web, git push, or submission; no NIST. Paired bootstrap 95 % CI, 10,000
resamples, `numpy.random.default_rng(0)`, molecule-level; rule semantics byte-identical to
`an_xmodel_arms.py`.
