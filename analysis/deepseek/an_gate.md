# AN-GATE — the 0.524 notebook's rerank gate, and what would gate it better on the clean sim

## Defaults rejected

The three approaches most people would try first (pre-registered before any bench number was computed):

1. **Sweep all six example signals (adduct, instrument, precursor mass, list size, top1–top2 gap, formula
   agreement) on the full bench and crown the best AUC.** Rejected: 234 molecules, 22 of them hurt — the
   winner would be selection noise. Used instead: the an_xaudit md5-parity fit/test split (107/127), a
   threshold grid frozen on the fit half, and the whole grid reported on the test half (all 34 arms), so
   nothing is crowned post hoc.
2. **Measure helped/hurt on the bigger benches** — the v66 sim (348 molecules) or hardbench (2,932).
   Rejected: an_xaudit proved 348/348 and 2,932/2,932 of those truths are train structures their ranker
   memorised; a helped/hurt split there is not trustworthy. v69-fair only.
3. **Replay the public notebook's gate on the public LB** (submit gate-on/gate-off arms), or fake the one
   gate component this pipeline lacks (its "external-library stage left rank 1 alone" check has no analog
   here). Rejected: no Kaggle runs in this task, and inventing a component would corrupt the comparison.
   Only the two reproducible parts are used, and the missing part is declared.

Checks on what I did use: the late-rerank definition is forced by this pipeline (the PubChem merge runs
*before* fusion and the fair config turns every other late knob off — §2), the fit/test split is the same
deterministic one an_xaudit published, and every gate signal is computable on the real board from
artifacts the notebook already writes (no truth information). The one protocol amendment is disclosed
where it happened (§4).

## Verdict

**The gate (task 1).** omerfarukmerey's 0.524 notebook reranks *only outside* its "weak" group. A molecule
is weak when all three hold: best library cosine `library_max < 0.825`, the external-library stage left
its rank 1 unchanged, and all of its spectra are positive mode. Weak molecules get their pre-overlay
snapshot back, undoing the last three rerankers (formula-consensus overlay, AN2 analog insert, ICE+GL
isomer fusion) at once; everyone else keeps the fully reranked list. That arm was worth +0.003 on the
public board (0.521 → 0.524).

**The test (task 2).** On the leak-free judge (v69-fair clean sim, 234 np molecules) the only late rerank
this pipeline has is the GLACIER(+ICEBERG) z-fusion inside c19 — the direct analog of the 0.524
notebook's third stage. It **helps 111 / hurts 22** (net **+0.1466** MRR@25; ship 0.621 vs fused 0.474),
gains rank 1 forty-five times and loses it three. **No gate — the public one or any unused-signal one —
finds a subgroup where undoing it wins: none of the 34 preregistered gate arms has a positive point
estimate on the frozen test half** (the two least-bad cross zero: −0.011 [−0.026, +0.004] and −0.018
[−0.039, +0.003]); the oracle gate that picks exactly the 13 test-half hurt molecules would be worth
**+0.0163** [+0.0061, +0.0296] (+0.0149 [+0.0067, +0.0253] on the full bench).

**On separation alone, two unused signals do beat the public gate's signals**: precursor mass (heavier →
hurt; test-half AUC 0.742 [0.582, 0.880], paired difference vs the public gate +0.370 [+0.196, +0.536])
and the engine-1 ranker's top1–top2 score gap (smaller → hurt; 0.698 [0.511, 0.860], +0.326 [+0.131,
+0.504]). The public gate's reproducible parts separate *worse than chance* on the test half (combined
AUC 0.372): its lib-weak molecules are exactly where the GLACIER fusion helps most here.

**Why the 0.524 result cannot be confirmed here:** the clean sim has zero absent-truth queries (the board
has 38.8 %). Their +0.003 came from protecting rank 1 on lists whose answer is at rank 1 or missing; on
this bench every truth is present and the rerank is net-positive. The judge can neither confirm nor deny
their board arm — it only says that on present-truth queries, for this pipeline's late rerank, the public
gate points backwards and nothing cheap predicts the 22 hurt molecules well enough to act on.

---

## 1. The gate in the 0.524 notebook (task 1)

From `ref_notebooks/1205/omerfarukmerey_casmi26-lb-0-524-rerank-only-where-it-helps` (cells 37, 42, 44):

- **[NEW 1]** cell 37 copies `submission.csv` → `submission_pre_overlay.csv` right before the last three
  stages (formula-consensus overlay, AN2 analog rank-2 insert, ICE+GL isomer fusion).
- **[NEW 2]** cell 42 `_weak_group()`: a molecule is weak iff
  1. `library_max < 0.825` (max library cosine, from `frozen_candidate_evidence.parquet`),
  2. the external-library stage left rank 1 alone (`submission_pre_apex_extlib.csv` rank-1 SMILES ==
     `submission_pre_uniq.csv` rank-1 SMILES),
  3. all of the molecule's spectra are positive mode (`test.parquet` `ionization_mode`).
  This is ishankarnick's 'restpos' stratum from the virtual-NP-tier notebook, rebuilt from pipeline files.
- **[NEW 3]** cell 44 `_strat()` (`STRAT_ON`, `STRAT_GROUP='weak'`, `STRAT_SNAPSHOT='submission_pre_overlay.csv'`):
  every weak molecule's shipped list is replaced by its snapshot list; non-weak molecules keep the
  reranked list. Runs last, list-swap only, error-safe.

Their own board ledger: merge of the two 0.521 notebooks = 0.521; this arm = **0.524**; two earlier
"fill weak lists" arms lost (0.517/0.518). The author notes the +0.003 is ~one molecule on ~125 public
ones and that the three rerankers were never ablated separately.

## 2. What "the late rerank" is on the leak-free judge

The v69-fair runs (`work/out_v69-fair0..2`, config verified in `kaggle/v69-fair0` cell 3) stage the
pipeline as: engine-1 (FPNet A + `newranker_npfree`) → engine-2 (megayak fair FPNets) → gated PubChem
merge (c17, **before** fusion) → `fuse2` RRF → **c19 ICE+GLACIER z-fusion** → FINAL_CLEAN/METRIC_TAIL
(dedup/fill only). Verified against the data:

- `rank_rows.parquet` carries `fused_rank` (post-RRF, pre-fusion-rerank) and `final_rank`/`sub_rank`
  (shipped). Truth ranks computed metric-aware (first `is_truth` row, the same key semantics the metric
  uses) cross-check **0 mismatches in 230** against `sim_ranks.csv`.
- The merge (c17) moves **no truth rank** (0 improved / 0 worsened / 234 unchanged between `final_rank`
  and `sub_rank`); `FRAG_GAP` never fires (every molecule has GLACIER coverage); DIVERSIFY, BACKFILL,
  shields, pop-final are all off in the fair config.
- So the measured late rerank = `gl_fuse.rerank_multi`: within each same-formula group of the top 60,
  re-sort by `z(ranker score) + 1.5·z(GLACIER) + 1.0·z(ICEBERG)`, slot-preserving, min 2 covered
  members. ICEBERG covered 6/234 molecules; GLACIER all 234.

This is the same kind of stage as the 0.524 notebook's ICE+GL (their rank-1-changing isomer re-scorer);
their overlay and AN2 insert do not exist in this pipeline, so the measured bundle is the faithful
subset — and the one whose "where must it not act" question is answerable here.

## 3. Helped vs hurt on the clean sim

| | n | truth rank | MRR@25 |
|---|---|---|---|
| fused list (pre) | 234 | — | 0.47441 |
| shipped list (post rerank) | 234 | — | 0.62102 |

Rerank effect per molecule: **helped 111** (truth rank better after), **hurt 22**, unchanged 101; net
**+0.1466**. Rank 1: gained 45, lost 3. The 22 hurt: median mass 401 Da vs 326 for helped; 19/22 have
`lib_max < 0.825` (the public gate's condition); only 3 had the truth at rank 1 before (the population
the 0.524 arm protects); 4 fell out of the top 25 entirely (ranks 7→25+, 16→25+, 22→25+, 23→25+ — pushed
out by slot-preserving re-sorts inside crowded formula groups). Anatomy table:
`analysis/deepseek/work/an_gate_hurt.csv`.

## 4. The gate test (task 2)

Protocol: md5(mid)-parity fit/test split (107/127, same as an_xaudit). Preregistered primary family =
"top1–top2 score gap from a different engine" (the task's own example), instantiated two ways from
engine-1: FPNet A's raw score (`fz_gap`) and the shipped engine-1 ranker's score (`old_score` →
`old_gap`). Direction + threshold chosen **on the fit half only** from {tertiles, median} × {≤, >};
disclosed amendment: the originally-bound FPNet-A instantiation showed no fit separation (AUC 0.53) while
the ranker-score instantiation did (0.667), so the fit half picked `old_gap ≤ 2.908` as the frozen
primary before the test half was touched. Secondary signals (formula crowding, list size, precursor-mass
tertiles, [M+H]+ presence, instrument, cross-engine formula agreement at rank 1) got the same fit-half
treatment. Public gate = the two reproducible parts (`lib_max < 0.825` ∧ positive-only), not fitted.

**Separation** (hurt-vs-helped among rank-changed molecules; test half; AUC > 0.5 = separates, bootstrap
10 000, rng(0)):

| signal | AUC | 95 % CI |
|---|---|---|
| precursor mass (Da; heavy → hurt) | **0.742** | 0.582 – 0.880 |
| engine-1 ranker top1–top2 gap (small → hurt) | **0.698** | 0.511 – 0.860 |
| FPNet-A top1–top2 gap | 0.493 | 0.308 – 0.682 |
| public part: lib_max < 0.825 | 0.460 | 0.325 – 0.578 |
| public part: positive-only | 0.357 | 0.272 – 0.461 |
| public gate (both parts) | 0.372 | — |
| GLACIER's own top1–top2 gap | 0.415 | 0.259 – 0.577 |
| candidate-list size | 0.451 | 0.293 – 0.592 |
| formula crowding (modal-formula count) | 0.430 | 0.268 – 0.593 |
| formula agreement engine-1↔fused rank 1 | 0.462 | 0.375 – 0.500 (prevalence ≈ 1: vacuous) |
| instrument = timsTOF | 0.52 (fit) | untransferable — the hidden test is timsTOF only |

Paired differences vs the public gate (test half): mass **+0.370** [+0.196, +0.536]; small-gap **+0.326**
[+0.131, +0.504]. Formula agreement, list size, adduct presence and GLACIER's own gap do not separate;
the two working signals are mass and the engine-1 confidence gap.

**Intervention** — undo arm: inside the gate restore the fused list, elsewhere keep the shipped list
(the 0.524 notebook's construction). Test half (127 molecules, 13 hurt):

| gate | n | helped/hurt in gate | W / L | rank-1 win / loss | ΔMRR@25 | 95 % CI |
|---|---|---|---|---|---|---|
| public gate (lib<0.825 ∧ positive-only) | 39 | 22 / 1 | 1 / 22 | 1 / 14 | −0.0726 | −0.1067 … −0.0407 |
| — lib part alone | 98 | 56 / 10 | 10 / 56 | 2 / 24 | −0.1376 | −0.1800 … −0.0967 |
| — positive-only part alone | 45 | 24 / 1 | 1 / 24 | 1 / 14 | −0.0746 | −0.1089 … −0.0427 |
| **primary: old_gap ≤ 2.908** | 57 | 29 / 10 | 10 / 29 | 1 / 5 | −0.0429 | −0.0697 … −0.0182 |
| — fz_gap variant ≤ 0.883 | 59 | 36 / 6 | 6 / 36 | 1 / 9 | −0.0669 | −0.0964 … −0.0390 |
| least-bad grid arm: old_gap ≤ 1.611 | 22 | 13 / 6 | 6 / 13 | 1 / 0 | −0.0113 | −0.0263 … +0.0036 |
| least-bad mass arm: mass > 401.9 Da | 41 | 15 / 8 | 8 / 15 | 2 / 4 | −0.0178 | −0.0393 … +0.0028 |
| ORACLE (exactly the 13 test hurt) | 13 | 0 / 13 | 13 / 0 | 2 / 0 | **+0.0163** | +0.0061 … +0.0296 |
| undo everywhere | 127 | 66 / 13 | 13 / 66 | 2 / 26 | −0.1537 | −0.1953 … −0.1115 |

Full bench tells the same story (public gate: −0.0715 [−0.0984, −0.0460]; oracle +0.0149 [+0.0067,
+0.0253]; everywhere −0.1466), and the mirror arm — the 0.524 notebook's actual policy, "rerank only
outside the gate" — loses −0.0751 [−0.0991, −0.0523] vs always-rerank. **Across the entire preregistered
grid (5 signals × 3 thresholds × 2 directions + 4 binary = 34 arms), zero arms have a positive point
estimate on the test half** (`work/an_gate_grid_test.csv`); the two least-bad have CIs crossing zero, and
the mass arm still pays 2.5× helped-loss mass per hurt-win mass.

## 5. Reading

- **The 0.524 gate's signals select the wrong molecules on this bench.** Weak-library molecules are where
  the library contributes nothing and GLACIER's simulated spectra are the strongest discriminator — the
  fusion wins most there. The public gate's real board value must come from its second component (the
  extlib stage left rank 1 alone) and from the absent-truth population, neither of which exists on this
  judge.
- **The unused signals separate but do not pay.** Heavy molecules (GLACIER's simulations degrade with
  size, and crowded high-mass formula groups give the slot-preserving re-sort room to push the truth out)
  and low-confidence engine-1 lists are honestly enriched for hurt — hurt molecules are 35 % of the best
  mass gate's changed molecules (8/23) vs 16.5 % on the test half overall — yet undoing still nets
  negative: the mass arm pays 2.5× helped-loss mass per hurt-win mass (the frozen primary gap gate pays
  5.4×). The oracle cap is small (+0.0149 full bench) because 45 of 48 rank-1 events are rerank *wins*.
- **The rerank's errors are not low-GLACIER-margin errors** (its own gap separates at 0.415) — they are
  simulation mistakes, which is why nothing cheap predicts them.
- Board expectation if anyone ships such a gate anyway: the board's absent-truth share (38.8 %) sits
  outside this measurement entirely, and the 0.524 arm's value lives there. For present-truth queries
  this bench says: let the rerank act, mass and engine-gap gating included.

## 6. What this does not establish

- The board's helped/hurt for the 0.524 notebook's own three rerankers (different pipeline, and their
  overlay/AN2 stages do not exist here).
- Whether the mass / engine-gap separation survives the absent-truth population or the board's mode and
  instrument mix (positive-only is 41 % here; the board's share is unknown but likely different).
- Any statement at n=13 test-half hurt beyond direction: the mass CI [0.582, 0.880] excludes 0.5 but no
  intervention arm reaches a positive point estimate (the two least-bad cross zero), so nothing here is a
  deployable gate.
- Single pipeline (config-S, GL_LAM 1.5): a different GL_LAM moves both helped and hurt sets.

## 7. Reproduce

```
py -3.11 -X utf8 analysis/deepseek/an_gate_feats.py    # per-molecule table (234 rows) -> work/an_gate_feats.csv
py -3.11 -X utf8 analysis/deepseek/an_gate_main.py     # preregistered gates, undo arms, CIs -> work/an_gate_main.json
py -3.11 -X utf8 analysis/deepseek/an_gate_extra.py    # AUC CIs, full grid, hurt anatomy -> work/an_gate_auc_ci.csv,
                                                       #   work/an_gate_grid_test.csv, work/an_gate_hurt.csv
```

Judge inputs: `work/out_v69-fair{0,1,2}/{rank_rows,eng1_rows}.parquet`, `sim_ranks.csv`, `sim_truth.csv`;
query metadata from `work/msgpt/sim{k}_test.parquet` (adduct, ionization_mode, instrument_type,
precursor_mz). Paired molecule-level bootstrap, 10 000 resamples, `numpy.random.default_rng(0)`. Files
written only under `analysis/deepseek/`. No Kaggle push, no submit, no web, no NIST.
