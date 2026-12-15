# R12_LEADER — how the winners find the right structure, and five probes that could still move 0.531

Written 2026-12-10. Base: `kaggle/p531s` (sanpier 0.531), decoded at `analysis/outside/p531s_decoded/`.
Board: public ≈ 125 scored molecules (31 % of test), private 400. One rank-2→1 flip = **+0.004** public.
Tie band: |Δ| < 0.008. Jitter baseline: **+0.003 for free** (tie-averaged 1/r is convex in rank).

Read with: `budget.md` (buckets), `absent.md` (the absent bucket, NO-GO), `r12_history.md` (the 256-arm
ledger), `r12_ablate.md` (17-stage ablation ledger), `an_gold.md` (the rank-1 judge), `big_presence.md` /
`big_identity.md` (where the missing truths live).

---

## Defaults rejected

The three things most teams would try first, and why the record kills them here.

1. **"Add the right database" — the literal CASMI-winner recipe.** The 2016 CASMI paper's headline was that
   CFM-ID's top-5 on CASMI 2016 went **66 % → 94 % because the right database was attached**, not because the
   algorithm changed ([database-boosting paper](https://link.springer.com/article/10.1186/s13321-017-0219-x),
   re-analysed by EPA in [Metabolites 10(6):260](https://www.mdpi.com/2218-1989/10/6/260)). We already carry
   every database the competition hosts: pool 710,701 (train 248,440 + COCONUT 436,515 + COCONUT-2026-10
   25,746), the 105.9 M PubChem tier, PubChemLite 385,760, ChEBI/LIPID MAPS 62,744, LOTUS 153,964
   (`big_presence.md` §1). On the stratum that matters — 897 timsTOF class-3 truths — the specialty stores
   hold **3**, and the PubChem tier holds **875/894 (97.9 %)**. There is no database left to add; the lever
   was spent before we arrived.
2. **"Tune another fusion weight / another λ."** 58 arms, 5 wins, mean −0.005, best +0.007; across the whole
   campaign 256 one-knob arms produced 16 wins (6.3 %), mean −0.007, **ceiling +0.009** — two rank-1 flips
   (`r12_history.md` §3). Our own final layer is a fixed-weight sum
   (`cell_14_dec0.py:104-118`: `1/(3+baseline_rank) + 0.75/(3+neural_rank) + 0.12·pop/20 + 0.12·spec +
   0.12·np`) and the e160 stage is a second fixed-weight sum (`cell_37_dec0.py:809`: ICE .25 / GL .25 /
   V10 .22 / V9 .10 / CP .10 / V11 .08). Re-weighting either one is the arm type with the worst measured
   record in the repo.
3. **"Promote the more popular / more NP-looking isomer."** 32 arms, 1 win, mean −0.013, worst −0.163; the
   board refuted it directly (`p524pop` = 0.460 vs 0.524, −0.064, promoting the better-documented
   same-formula isomer). The metadata-prior evidence in the literature is about *retrieval* — picking which
   database to search — not about re-ranking structures we already hold.

Mirrors of the same bet are also rejected: **wider PubChem** (board 0.518, `p531dp`; offline +0.0048 through
5 slots, `absent.md` R3), **a new candidate source** (80 arms, 3.8 % win rate, mean −0.010), **the
Enveda-180 "not in train" overlay** (3,719 structures, 0/3,719 in the pool, scored 0.490 = tie; closed as
NO-GO), and **de novo generation as a whole-file sweep** (FRIGID top-1 8.3 % ≈ +0.002, MIST 0/372 fires).

---

## What the research actually says

The single most useful number in the CASMI record is not a leaderboard score, it is the *decomposition*:
on the CASMI 2022 priority set the best full-coverage systems reached **adduct 94 %, molecular formula 94 %,
chemical class 69 %, and 2D structure only 26 %** (bonus set 96 / 95 / 77 / 29) —
[official results](https://fiehnlab.ucdavis.edu/resources/revisiting-casmi/results),
[FAQ](https://fiehnlab.ucdavis.edu/resources/revisiting-casmi/faq).
**Even the winners could only name the structure for a quarter of the molecules.** The 2D-structure step is
where CASMI is hard, and it is hard because the *structure universe* is the bottleneck, not because the ranker
is weak. Everything the winners did in 2016–2022 follows from that: put the right database on the machine
(66 → 94 % top-5), get the adduct right (94 %), get the formula right (94 %), and accept 26 % on the last hop.

Three consequences for this board, in order of size:

* **Our absent bucket is the CASMI 2D-structure problem.** 38.8–44 % of hidden truths are not in our 25-lists
  (`budget.md` §2). On the train-side proxy, **894/894** of the hard timsTOF truths are already in our pool
  (889 as `src=1` train rows, 5 as `src=3`), and only **2 of 4,243** class-3 structures are genuinely absent
  (`big_identity.md`). So the bucket is "in our pool or in the 105.9 M tier, outside our slots", not "a
  missing catalogue" — the same shape as CASMI's 26 %.
* **The deepest *measured* gap between CASMI and us is not retrieval, it is that CASMI's formula and adduct
  layers are 94 % accurate while ours are implicit.** We never assign a formula to a query; we match a mass
  window and let the candidate list carry whatever formula the pool had. The two cheap rank-1 rules we have
  never tried both read the *query's adduct set*, which is the one piece of evidence CASMI shows is reliable.
* **On the ordering side, the published state of the art has moved from fixed fusion to learned relative
  ranking.** [MS-AGG](https://arxiv.org/abs/2611.40614) fits a LambdaMART over annotation-model scores plus
  candidate-level features and reports **46.98 ± 0.21 % Hit@1** against **35.94 %** for its strongest
  constituent and **40.38 %** for a pointwise logistic regression, across five candidate-pool settings on
  MassSpecGym and Spectraverse. Our stack is the "fixed-rule fusion" half of that comparison.

### Where the absent truths come from — the short answer

| candidate store | holds the hidden class-3? | evidence |
|---|---|---|
| our own pool (train + COCONUT + COCONUT-2026-10) | **yes for 894/894** of the train-side timsTOF proxy | `big_identity.md` §1 |
| PubChem tier 105.9 M | **875/894 (97.9 %)** under either key convention | `big_identity.md` §2 |
| COCONUT 2.0 / COCONUT-2026-10 / LOTUS / ChEBI·LIPID MAPS | 0 (they are inside the pool by construction) | `big_presence.md` §2 |
| MassBank / MEGx / NATx / MACROx / Selleck / extlib | **3 of 897** on the timsTOF stratum | `big_presence.md` §2 |
| de novo generation | the only route for structures in no database | FRIGID 8.3 % top-1 measured here; MARLIN 19.18 % formula-free top-1 on NPLIB1 ([arXiv 2607.04774](https://arxiv.org/html/2607.04774)) |

The truth sits at **median popularity rank 2,690** inside a median 14,034-row ±10 ppm window, and only **2 %**
of truths are inside the top 60 by any affordable view (`big_presence.md` §3 Test 2, `absent.md` §2b). That is
the same arithmetic as CASMI: the molecule is in the catalogue, the catalogue is 10⁴ wide, and the answer is
at rank 600.

---

## The board arithmetic every probe has to clear

| bucket | share of hidden molecules | MRR mass | ceiling if fixed |
|---|---|---|---|
| rank 1 | 44.0 % | 0.440 | — |
| ranks 2–5 | 8.5 % | 0.037 | **+0.048** |
| ranks 6–25 | 3.3 % | 0.004 | +0.029 to rank 1 |
| absent (not in the 25) | 38.8–44 % | 0 | +0.388 (unreachable, see `absent.md`) |

`absent.md` verdict: the absent bucket needs **≥ 5.3 % of it recovered at rank 1** to clear the tie band,
and the best deployable rescue ever measured recovers **1.24 % of it** (+0.0048 through the 5-slot merge).
So no probe below tries to fix the absent bucket wholesale — idea 4 does, but only as a *routed, bounded*
slice of it.

**Reading rule for every arm.** Public LB ≈ 125 molecules: one rank-1 flip = 0.004, one rank-2→3 = 0.0013.
Deltas under 0.008 are ties on the private 400. A tie is "no harm found at board resolution", never "the
change did nothing". And **an arm that is not beaten by its own random-jitter control is not a result**:
tie-averaged MRR@25 is convex in rank, so jitter alone is worth ≈ +0.003
(`ideas3_dsv4f.md`; the placebo permutation was pushed but never submitted, so we have no scored null).

---

## Idea 1 — a learned *within-query* ranker over the 25 we already ship

**Mechanism.** Replace the fixed-weight sort that decides ranks 2–25 with a group-wise gradient-boosted
scorer fitted on candidate rows. The MS-AGG result says the architecture is worth ~11 points of Hit@1 over
fixed-rule fusion; the training data is the hard part, and here the data is *public and already written*:
`ext/dmitriigluzdov__casmi26-open-model-and-candidate-resources/` ships `rank_train.npz`
(142,762 candidate rows × 31 features, with `Y` = is-correct, `G` = query group, `M` = simulated situation:
0 = the answer still has reference spectra, 1 = its spectra were removed), CC0, with the feature order
documented as library similarity (5), analogue evidence (9), candidate count (1), fingerprint-model logits
(6), fragment match (4), channel agreement (6). The author is at **0.542** on the public board — above the
0.540 gold threshold — and the bundle is a reproducibility copy of his own notebook, so this is a *copy* of
the one change type that has a positive board record (23 copies: 13 wins, mean +0.003 excluding the
wrong-image run; a copy against a **newer** notebook averages +0.007).

**Exact change (one new cell, no edits to existing cells).** Insert a cell between `cell_37_dec0.py` and
`cell_41.py`:
1. attach `casmi26-ranker-features` (or the bundle above) as a Kaggle dataset;
2. fit a group-wise GBDT on `rank_train.npz` (sklearn `HistGradientBoostingClassifier` with per-group sample
   weights, or LightGBM with a wheel attached — the Kaggle image has LightGBM);
3. build the same 31 features for our 25 candidates/molecule from artefacts we already write:
   `neural_candidate_features.parquet` (`library_max`, `baseline_rank`, `n_spectra`, `n_adducts`,
   `neural_cos/fp/score`), `frozen_candidate_evidence.parquet` (`main_rank`, `prefusion_rank`,
   `engine2_rank`, `pubchem_rank`, `ice`, `gl`) and the six model score dicts exported by `cell_37`
   (`_C2_E160_STATE`: ICEBERG, GLACIER, V10, V9, CP, V11);
4. re-order **ranks 2–25 only**. Rank 1 is not touched: class 1 is solved (15 % of hidden, MRR 0.918, 85 %
   at rank 1) and must be protected (`budget.md` §3, "Class 1 is solved and must be protected, not optimised").

**Why it could move the hidden set when the public stack is flat.** Buckets (b) and (c) together hold 11.8 %
of hidden molecules and 0.041 MRR of mass. The e160 stage is a *sum of six z-scores with fixed weights*
(`cell_37_dec0.py:809`); a learned ranker can express the rule that a fixed sum cannot: "if ICEBERG is blind
for this molecule, trust the fragment channel", "if the library channel is missing, trust the fingerprint
logits". The released training rows contain situation `M=1` — *the answer's reference spectra were removed* —
which is exactly our weak group (`library_max < 0.825`, ≈ 2/3 of the hidden board, 0/12 on the visible set).

**Cost on Kaggle T4.** Feature build 20–30 min CPU (10,000 candidate rows; no GPU), fit ≈ 2 min,
inference instant. **Under 1 h.** No new model downloads, no internet in the scoring rerun (dataset attached).

**Risk.**
* The bundle documents the feature *order*, not prvsiyan's `rank_features()` semantics; a mismatch produces a
  ranker that trains on one feature meaning and is applied to another. Mitigation: recompute the features from
  the upstream `prvsiyan/casmi26-analog-propagation` notebook if the semantics are ambiguous, and **fail
  closed**: if the fitted model's training AUC is below the single strongest feature's AUC, the cell writes
  the input list unchanged.
* The bundle itself says "complete molecular independence cannot be certified from the files alone" for the
  simulated rows, so this can inherit the leak-inflation that killed `rr8full` (offline +0.026, board +0.003).
* We have **no leak-free bench that can pre-screen it**: the SIM is conditional (0.58 % absent vs 38.8 %),
  hardbench truths are competition-train structures (rr8 leak-inflated), and the released test file is
  train-derived. So this is a 1-slot gamble, not a pre-priced arm. Budget +0.004..+0.008, ceiling +0.019
  (25 %–40 % of bucket b's +0.048, per `budget.md` §6 #1).

**Random-jitter control (required).** Two arms, both reported:
* *label control* — refit on `Y` randomly permuted within the released rows, 100+ draws, choose the draw
  with the best fit-half score;
* *score control* — keep the fitted ranker but add zero-mean Gaussian jitter to its per-candidate scores with
  σ matched to the ranker score spread, 100+ draws, fit-selected over the same grid.
The arm must beat **both** best draws. Report the whole distribution, not the max.

---

## Idea 2 — cross-spectrum unanimity as the rank-1↔2 arbiter

**Mechanism.** A molecule in the hidden set is one molecule: it has 1–16 spectra over 10 adducts (the
competition's own architecture map says so: `cell_06.py:12` "MS/MS Spectra · 1-16 per molecule · timsTOF,
adduct, polarity, collision energy"; our released test file has 7 adducts and a median 3 spectra/molecule,
1,213 spectra over 400 molecules). The truth must explain *all* of them; a wrong isomer usually explains one
well. But our fusion collapses a molecule to **one score per model** (`cell_37_dec0.py:809`, per-model dicts
of `smiles → score`), so per-spectrum disagreement is discarded by construction. The cheap statistic that
recovers it: for the current rank-1 and rank-2 only, score each candidate separately on each individual
spectrum of the molecule and compare the *pattern of wins*, not the mean.

**Exact change (one new cell).** After `cell_37` step 6 and before `cell_41`:
* for each molecule whose `effective_query_spectra.parquet` holds **≥ 2 distinct adducts** and whose
  incumbent leader has `library_max < 0.825` (weak group only → the solved class-1 stratum is never touched);
* compute `frag_rescore` (MetFrag-lite / FRNet, already resident — `cell_12_dec0.paired_scores` calls exactly
  this function per spectrum) for the rank-1 and rank-2 candidate on **each** individual spectrum;
* swap ranks 1↔2 iff the rank-2 candidate wins on a strict majority of the molecule's spectra **and** never
  loses by more than a fixed margin on any single spectrum. The margin is fixed at 0 by construction (no
  threshold search); a second arm may fit it on the fit half of the `an_gold` judge.

**Why it could move the hidden set.** The loss centre is bucket (b): 8.5 % of molecules at ranks 2–5, 0.037
MRR mass, ceiling +0.048. A 1↔2 swap is the cheapest geometry on the board — 18 public rank-1 swap/lock arms,
mean −0.000, worst −0.008 (`r12_history.md` §3) — and the class-1 gate bounds the downside to the weak group
alone, where the incumbent rank-1 is only ~40 % accurate. The dual-mode stratum is where the rule should
bite hardest: dual-mode molecules sit at rank 1 only 33 % of the time versus 51 % for positive-only
(`budget.md` §3), and `an_neg` measured that the spectrum model scores **zero** on [M−H]⁻ candidates, so the
two polarity views disagree and nothing arbitrates between them.

**Cost on Kaggle T4.** 2 candidates × ≤ 16 spectra × 400 molecules = ≤ 12,800 fragment scorings, each on
~230 peaks. The fragment scorer is already loaded and warm; **well under 1 h**, no new downloads.

**Risk.**
* The fragment channel is the weakest one we own: `ideas3_dsv4f.md` killed a cheap fragmentation arm whose
  entire offline gain was Jensen tie-breaking (122/297 pairs still tied; pair direction 78 > 97). A swap that
  fires on near-ties is *exactly* that artefact, and the metric punishes it: a wrong swap costs 0.5/125 =
  0.004, the same as a right swap gains. So the precision has to exceed 50 %, and the arm may well not.
* `absent.md` R2 (formula-level adduct re-voting) measured **exactly 0.0000** and fired on 4/1,960
  molecules. Ours is a different statistic (per-spectrum unanimity on present candidates, not formula
  re-voting on absent ones) but the family has a bad prior.
* If the pipeline's `effective_query_spectra.parquet` subsamples to ≤ 2 spectra per (adduct, CE-decile)
  bucket (as `cell_09_dec0.py` / `cell_12_dec0.py` do), the "individual spectra" we can score are already a
  subsample; the rule then sees the representative of each bucket, not all 16. Check the audit before running.

**Random-jitter control (required).** Same rule, same firing set, with the per-spectrum scores replaced by
zero-mean Gaussian jitter with σ matched to the real per-spectrum score spread; **≥ 100 draws**, fit-selected
over the margin grid (including the zero-margin arm). The arm must beat the best jitter draw. Also report
fire count and win/loss, and treat "fires on > 30 % of weak-group molecules" as a red flag for tie-breaking.

---

## Idea 3 — the fusion-pruned 26–40 rescue (the only clean ≥ +0.015 offline gain we own)

**Mechanism.** `probe26` found nothing at ranks 26–50 of the *produced* list, but `topn` re-ran the engine
rows and found **93 truths entering the top 25** when the rerank window is widened from 25 to 40 with
λ = [0.5, 1.0] on the fusion score: **+0.0171 MRR** on the NOT_TRAIN split [+0.0083, +0.0262], fix:break
**15 : 7**, and **+0.0182** on the CLEAN split — the only clean ≥ +0.015 result in the whole budget
(`budget.md` §6 #2). The published framing agrees: formula-restricted candidate pools are a standard
setting in which learned aggregation beats fixed fusion (MS-AGG evaluates five candidate-pool settings), and
the CASMI decomposition says the 2D step is a *recall* problem.

**Exact change.** In the stage that produces the final 25, keep the engine rows that fusion drops at
positions 26–40, rescore them with the same neural + GLACIER ensemble already used for ranks 1–25, and splice
the survivors back into the 25 at the tail, with the fusion weight λ = 0.5 on rank 1 and 1.0 elsewhere
(the `topn` setting; `cell_02.py` gains one constant, `TOPN_WINDOW = 40`, `TOPN_LAM = (0.5, 1.0)`).

**Why it could move the hidden set.** Bucket (c) — truths shipped at ranks 6–25 — is 3.3 % of molecules and
carries only 0.004 MRR, but its ceiling to rank 1 is **+0.029**; the ranks 2–5 channel also gains when a
rescued row is a truth, because a truth at rank 30 promoted to rank 20 still beats nothing, and the
`fix:break 15:7` ratio says 15 of 22 rank changes are corrections. Board expectation **+0.004..+0.008** —
i.e. right at the tie band, which is why it must carry a jitter control and must be read as "tie = keeper"
rather than "no effect".

**Cost on Kaggle T4.** +15 rows/molecule to rescore = 6,000 extra candidate rows through the neural ensemble
and into the GLACIER same-formula groups. GLACIER is budgeted at
`min(1500, max(120, (left-360)·0.45))` s (`cell_37_dec0.py:776`), so the incremental GPU cost is
**20–35 min**, inside the 1 h allowance. But it eats the session guard: `TIME_GUARD_HOURS = 7.5`,
`P5_TAIL_SESSION_S = 8.0 h`, `FR325_SESSION_S = 8.2 h`, `APRIOR_SESSION_S = 8.65 h`,
`E180X_SESSION_S = 8.80 h`, against a 9 h Kaggle GPU limit (`cell_02.py:19,75,81,85,97,113,127,133`).

**Risk.**
* **The guard chain is the real risk.** The commit-run audits show stages being skipped by the time guards;
  a wider window can push APRIOR / UNIQ / NPX / E180X past their guards and silently drop them, and the arm
  then loses more than it gains. Mitigation: buy the time back by trimming `P5_TAIL_BUDGET_S` (5400 s) or by
  skipping the P5 tail for this arm, and **read the stage audit JSONs after the run** — an arm that reports
  `APRIOR skipped` is not a clean test of the rescue.
* GLACIER's cost is super-linear in group size (same-formula groups), so +15 rows may cost more than the
  linear estimate. Cap the extra rows at 10 if the first run's GLACIER audit shows a blow-up.
* `p531dvt` (deep CP+V11 on the same tier) was pending on 12-09 and reads the same machinery. **Read it
  first**: if deep CP+V11 lost, the deep-rescoring family is closed and this arm should be dropped, because
  both are "score more rows with the same models".

**Random-jitter control (required).** Same widened window, same λ grid, with the rescored rows' model scores
replaced by zero-mean Gaussian jitter matched to their spread; **≥ 100 draws**, fit-selected over
λ ∈ {0.0, 0.25, 0.5, 0.75, 1.0} × window ∈ {25, 30, 40}. The arm must beat the best jitter draw *and* the
window-25 control.

---

## Idea 4 — route the class-3-like molecules to a generator, rank-1 only

**Mechanism.** The host's own class definition is the routing signal: **class 1** = the structure is in a
public spectral library (found by similarity to the training spectra), **class 2** = it is in PubChem or
COCONUT, **class 3** = it is in neither, so it must be generated. CASMI 2022 winners reached 26 % on the 2D
step precisely because class-3 answers can only be produced, not retrieved. The current pipeline spends the
same 25 slots on every molecule; for a class-3 molecule every one of those 25 is wrong, and a generator's
top-1 has MRR value **1.0** while a retrieved top-1 has value 1.0 only if it is exactly right. So the whole
value of the arm is in the *routing* and in *not displacing* good lists.

**Exact change.** In `cell_14_dec0.py` (final layer) and one new cell:
* **route**: a molecule is *class-3-like* iff (i) `library_max < 0.825` (weak group), and (ii) **none** of its
  25 candidates carries a PubChem-tier or COCONUT membership flag (`pool_popularity.csv` columns
  `np_coconut`, `np_lotus`, `src_natural_product`, already loaded at `cell_14_dec0.py:17-30`, plus the tier
  flags `pc_np.npy` where attachable). Those are the only two flags that mean "this structure exists in a
  public database", so a list with none of them is a list where retrieval has already failed.
* **generate**: run a formula-conditioned de novo model on the routed molecules only. Preferred checkpoint:
  **MARLIN** (19.18 % top-1 formula-free on NPLIB1, [arXiv 2607.04774](https://arxiv.org/html/2607.04774));
  fallback FRIGID (14.94 % on NPLIB1; our own measurement: 8.3 % top-1 on our bench). Both are permitted:
  the host confirmed MassSpecGym/NPLIB1-trained checkpoints are allowed (`t761105`), and NIST-derived weights
  are prohibited, so the *NPLIB1* checkpoint and not the NIST one must be attached.
* **insert**: the generator's top-1 goes to rank 1 of the routed list; the current rank-1 moves to rank 2; the
  rest of the list is untouched. Fail closed: if the generated structure's formula does not match the query's
  neutral mass within 10 ppm, the list is left unchanged.

**Why it could move the hidden set.** This is the only probe here that touches the 0.388-ceiling bucket, and
it does so on the sub-population where retrieval has *provably* failed. Arithmetic: class-3 ≈ 40 % of hidden
= 160 molecules; the routed set is a subset of the weak group (≈ 2/3 of the board); at FRIGID's measured 8.3 %
top-1, 8 % of 100 routed molecules = 8 molecules promoted to rank 1 = **+0.02 MRR** — above the +0.015 bar.
At MARLIN's 19.18 % the same arithmetic gives **+0.048**, but NPLIB1 is a small-molecule formula-free
benchmark and CASMI26 is formula-known natural products, so 8–12 % is the honest expectation.

**Cost on Kaggle T4.** This is the tightest of the five. Diffusion/transformer generation for ~100–130
molecules with a few hundred samples each is the whole budget. **If the checkpoint plus its environment
exceeds the attachment limit, or if generation for 130 molecules does not fit in 60 min on the T4, the arm
does not ship.** That is a *pre-flight* check, not a mid-run discovery: run the generator on the 12 visible
commit molecules first and time it.

**Risk.**
* The "new candidate source" family is 3 wins in 80, mean −0.010, worst −0.067, and the two prior de novo
  attempts closed: FRIGID ≈ +0.002 and MIST 0/372 fires. The routed version is new, but the family prior is
  bad and must be stated.
* Compliance: NIST-derived intermediates and checkpoints are prohibited (750330); MARLIN's NPLIB1 checkpoint
  is allowed, but the *training data provenance* must be stated in the disclosure, and no NIST-derived
  intermediate table may be attached.
* Internet is off in the scoring rerun, so the weights and any tokenizer/embedding files must be attached as
  datasets; a missing file costs the whole run (`nn480-v2` failure mode: a missing dataset cost 0.458).
* The route's premise (a list with no database-flagged structure implies a class-3 truth) is an *assumption*:
  it also fires when retrieval simply failed on a class-2 truth. The formula gate keeps the damage at
  "a wrong rank-1 replaces a wrong rank-1", but the arm can still lose.
* Depends on `p531xn` (`ENABLE_NPX` off): if the NP-likeness stage is load-bearing, the weak group it shapes
  is the same population this arm routes.

**Random-jitter control (required).** For the routed molecules, replace the generator's top-1 with a
*random* structure from the same formula group (100+ draws, fit-selected over the insertion margin) and
measure the board delta of each draw. The arm must beat the best draw by more than the tie band — which is a
much higher bar than usual, because the *insertion position* (rank 1) is what carries the value.

---

## Idea 5 — make the dead `_LIB_GUARD` do its job (protect library-confirmed rank 1, weakly)

**Mechanism.** `cell_37_dec0.py:19` defines `_LIB_GUARD = 0.825` and never consults it. `_FORCE_LOCK_R1 = False`
(`cell_37_dec0.py:20`) leaves the SpecFC stage free to write rank 1, and the SpecFC call is made with
`w_spec=0.0` (`cell_37_dec0.py:735`), i.e. the spectral term of `_fc_evidence_order` is switched off and only
the documentation/formula-consensus term runs. The commit-run audit says SpecFC changed 10/12 lists and
**moved rank 1 once — and it did so while all 12 visible molecules were library-matched** (`library_max`
≥ 0.90, `r12_ablate.md` probe #1): the documentation consensus demoted a library-confirmed leader. Class 1 is
solved and must be protected (`budget.md` §3: "every LIB-gate arm only cost points" when it overrode the
library); the guard that encodes exactly that protection exists in the code and is disconnected.

**Exact change.** One line at the SpecFC call site in `cell_37_dec0.py`: pass `lock_r1=True` **only** when the
incumbent leader's `library_max ≥ _LIB_GUARD (0.825)` — i.e. implement the guard as a *conditional* lock
rather than the blanket `_FORCE_LOCK_R1 = True` that `r12_ablate.md` ranks as probe #1. Concretely:
`_ord_fc = _fc_evidence_order(_rows_fc, _neutral_masses.get(_mid), None, lock_r1=(lib_max_mid >= _LIB_GUARD), is_virt=None, w_spec=0.0)`.
This leaves the weak group (where the incumbent is only ~40 % accurate and where the 0.388 bucket lives)
completely untouched, and only forbids a documentation prior from overruling a library confirmation.

**Why it could move the hidden set.** It is the cheapest possible rank-1 rule: no new model, no new data, no
new threshold — one boolean. Its upside is bounded (the protected population is ~15 % of hidden molecules at
0.918 MRR, so the maximum recoverable is a fraction of 15 % × a small misfire rate) and its downside is
equally bounded, which is why the ledger's own probe #1 rates the chance that SpecFC *hurts* as **High**.
Expected board effect is a tie or ±0.004. It is on this list because it is the only probe in the repo with a
*documented misfire*: a stage that demoted a library-confirmed leader on the visible set, on a population
where the library is right 85 % of the time. If the hidden set has more library-matched molecules than we
assume (the visible 12 are 12/12 library-matched; the hidden set is estimated at ~1/3), this is the one probe
that can protect the solved stratum at near-zero cost.

**Cost on Kaggle T4.** **Seconds.** One boolean, no extra compute, no extra download. It also *removes* work:
fewer rank-1 rewrites downstream.

**Risk.**
* `_LIB_GUARD = 0.825` and `MASS_LIB_TAU = 0.90` are two different thresholds for "library-confirmed" in the
  same file; picking 0.825 (the unused one) rather than 0.90 is a judgement call, and the swap's own
  `C2_LIB_GUARD = 0.825` (`cell_41.py`) is the precedent for 0.825.
* The lock also freezes *correct* SpecFC promotions. On the visible 12 the lock would have cost 0 rank-1
  promotions (the audit shows 1 promotion, which is the misfire we are blocking) — but the visible set is
  12/12 library-matched and therefore cannot price the weak-group behaviour at all.
* If `p531xe` (`ENABLE_E180X` off) comes back as a **loss**, then E180X's tier-A demotion — a similar
  library-priority mechanism — is load-bearing, and this probe's logic ("library evidence should win") is
  supported, but the *magnitude* of the interaction is unknown. If `p531xe` comes back as a **win** (≥ +0.005,
  i.e. E180X hurts), the same evidence says library-priority logic is the thing that is broken, and this probe
  should be **dropped in favour of a SpecFC-off probe**. State the dependency: read `p531xe` first.

**Random-jitter control (required).** The arm changes a *boolean*, not a score, so the matched control is a
**rank-1 permutation placebo**: apply the same lock rule but permute the candidates within the molecule
uniformly (expected multiplier S(n)/n = 0.1526 at n = 25, the placebo already in `kaggle/p500/shuffle_cell.py`),
100+ draws, fit-selected. The arm must beat the best permutation draw — and, because the permutation placebo
is expected to *gain* ≈ +0.003 from convexity, "the arm ties the placebo" must be reported as "no effect",
not as "a win".

---

## What I am deliberately not proposing, and why

* **PRISM** (Enveda's own foundation model for life-science chemistry,
  [enveda.com/prism](https://enveda.com/prism-a-foundation-model-for-lifes-chemistry)): no public checkpoint,
  NIST-provenance of the pretraining corpus not established, and a ≤ 1 h T4 identification run is not
  credible. It is the most interesting thing in the organiser's own literature and the least usable thing in
  this repo.
* **FIORA** (`ext/fiora`, [Nat Commun 16:2298](https://www.nature.com/articles/s41467-025-57422-4)): permitted
  (MSnLib v7 only) and present locally, but `ext/fiora/resources/data/msnlib/` contains only
  `download_msnlib.py` / `Makefile` / `preprocess_msnlib.py` — no weights, no data — and a predictor that
  needs its own site-packages setup cannot be assembled and validated in one hour.
* **A second PubChem document-prior variant** (patents, PubMed, LSID separately — the arrays exist in
  `ext/dmitriigluzdov__casmi26-pubchem-popularity-prior`): the popularity/prior family is 1 win in 32, mean
  −0.013, worst −0.163, and the public write-up that tried it moved 0.517 → 0.520.
* **The Enveda-180 "not in train" overlay** (`ext/e180nit`, 3,719 structures): closed. All 3,719 are absent
  from the pool by raw key, canonical key and verbatim SMILES, their mass profile is 241–439 Da, and the
  overlay scored 0.490 = a tie.
* **A tail insert of new candidates at ranks 23–25**: 12 tail/rank-2–5 insert attempts, 0 wins
  (`r12_history.md` §3). Idea 4 inserts at rank 1 for a different reason (the inserted structure is the only
  candidate at all for that molecule), but the family's record still applies.

## Slot plan, with the dependencies

| order | idea | board expectation | must read first |
|---|---|---|---|
| 1 | Idea 1 (learned within-query ranker) | +0.004..+0.008 | `p531xe` / `p531xn` (12-09 slate, still PENDING) |
| 2 | Idea 3 (26–40 rescue) | +0.004..+0.008 | **`p531dvt`** — if deep CP+V11 lost, drop this |
| 3 | Idea 5 (conditional library lock) | 0 .. +0.004 | **`p531xe`** — if E180X-off wins, swap in a SpecFC-off probe |
| 4 | Idea 2 (cross-spectrum unanimity) | −0.004 .. +0.004 | its own jitter control; abort if precision < 0.55 |
| 5 | Idea 4 (routed generation) | −0.008 .. +0.02 | pre-flight timing + provenance; needs a slot and a dataset attachment |

Nothing here is a submission plan. Every arm is one board probe on `kaggle/p531s` with one change, and every
arm reports its random-jitter control before its delta is read as a result.

---

### Reproduce / cite

```
py -3.14 analysis/deepseek/r12_dryrun_check.py     # 1213 rows / 400 molecules, 7 adducts, 1-9 spectra/molecule
py -3.14 analysis/deepseek/r12_train_libs.py        # pool partition sizes, enveda-180 = 182,941 structures
py -3.14 analysis/deepseek/r12_cov_audit.py         # e180-not-in-train vs the pool (0/3719)
```

Local evidence: `analysis/deepseek/{budget,absent,r12_history,r12_ablate,an_gold,big_presence,big_identity,
classprior,ideas3_dsv4f}.md`; `analysis/outside/p531s_decoded/cell_{02,14,37,41}_dec0.py`;
`ext/dmitriigluzdov__casmi26-{open-model-and-candidate-resources,pubchem-popularity-prior}/`.
Web evidence harvested under `research/scrape/web/1209/` (leaderboard, disclosures, host rulings) and cited
inline above.
