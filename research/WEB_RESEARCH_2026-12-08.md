# Web research log 2026-12-08 (main session, Claude)

Goal: new ideas to raise public LB MRR@25 above 0.531 (p531s). Deadline 2026-12-14.
Rule: antialgorithm. Defaults rejected (already tried or closed, see HANDOFF.md 1-30, memory casmi26-findings):
popularity / vendor / organism priors, GLACIER fine-tunes, extra neural seeds, analog voting, library-match on warm
libs, E1 per-spectrum vote, conf-ordered cap, stepped-CE drop, negative-only lists in swap.

Status of each lead: NEW = not in our notes; KNOWN = already in notes; DEAD = closed by us.

## Log (newest at bottom)

### W1. Test-set facts (Kaggle data page, C&EN 2026-09 summary via search)
- Test = ~1,500 spectra of ~400 molecules, 1-16 spectra each (median 3), Bruker timsTOF, same pipeline as enveda-np-examples.
- Organizers: test molecules "have not been characterized in public datasets" = no public reference spectra (KNOWN, fits
  colder-library finding). C&EN page and TIMS-Bench bioRxiv both refuse bots (406/403): read in a browser if needed.
- TIMS-Bench (bioRxiv 10.64898/2026.05.23.724673, code github.com/enveda/tims-bench): Enveda's own timsTOF benchmark,
  45 plant NP ground truths. KNOWN name (forum), contents NOT read yet.

### W2. MS-AGG (arXiv 2611.40614, Hassoun lab, 2026-11-30; code github.com/HassounLab/MS-AGG) - NEW
- Learned listwise aggregator over FROZEN scorers (FLARE, ICEBERG, JESTR) + 16 derived features.
- MassSpecGym formula pools Hit@1: best single ICEBERG 35.9; fixed global z-mean 36.3 (scores only); LambdaMART on
  scores only 37.9 (+2); scores + derived features 47.0 (+11). Derived features alone 24.
- Derived features that carry the gain: (a) predicted-FP Tanimoto in 4 FP types (Morgan r3, r2, Avalon, AtomPair) vs
  one FP; (b) query-centred molecular neighbourhood: max/mean Tanimoto of the candidate to the structures of the
  query's top-K (10/30/100) library spectral hits; (c) candidate-centred spectral neighbourhood ("anchor"): take the
  candidate's structural neighbours that HAVE library spectra, max cosine of their spectra to the query; (d) joint.
- Adding derived features to a FIXED z-mean HURT (36.3 -> 30.4). Only a learned ranker can use them.
- Trained on the validation fold (frozen scorers trained on train fold) -> needs scorer outputs on held-out molecules.
- Oracle per-query feature choice 66% vs 47%: lots of room.
- Relevance to us: our fusion is fixed z-sum of 6 scorers (KEEP1). Our LGBM judge / LTR tries (r1bench 0.643 vs
  0.655, isobench "learned LTR ~0") used SCORES ONLY - the paper also finds scores-only learning gives ~+2. The +9 comes
  from neighbourhood features, which our analog cells use only as INSERTION, not as rerank FEATURES. Caveat: our
  "colder" library result (hidden truths have no close library relatives) likely shrinks (b)-(d).

### W3. Two-stage audit (arXiv 2611.28096, code github.com/ChristopherXMag/msms-retrieval-audit) - NEW details
- Coverage score: a peak explained by only a minority of shortlisted candidates counts more (IDF-like peak weight
  inside the shortlist). Pair + coverage +0.9 R@1; LambdaRank on 10 score + 26 mass-feasibility features +2.5 more.
- Rank-1 errors cluster by molecule: ICC 0.74; 64% of multi-spectrum molecules wrong on EVERY spectrum -> per-spectrum
  voting cannot fix them (matches our E1 = -0.067 on the board).
- Candidate-only prior (no spectrum) gets 7.9% R@1 vs random 0.4%: popularity-like priors inflate benchmarks (our
  board says priors hurt here: hidden molecules are uncharacterised).

### W4. Kaggle board + forum (2026-12-08 ~17:00 UTC, built-in browser)
- Public board = 31% of test (~125 mols); private = 69% (~275). Top: 0.578 Shehab, 0.575 pjmathematician, 0.574
  Terry&democat, 0.563, 0.562 ("trust CV !!"), ... 24th 0.545, 50th 0.539. 7,142 teams.
- Kaggle gold for >1000 teams = top 10 + 0.2% of teams ~= top 24 -> public gold line ~0.545 today.
- Strong teams with FEW entries: Harveen Singh Chadha 0.545 in 12 entries, Dergousov 0.539 in 11, Goodluck UCAS 0.539
  in 6, SpectraAI 0.547 in 19, Vladimir Iglovikov 0.541 in 15 -> a non-fork pipeline can reach ~0.545 fast.
- Forum is mostly noise ("disclosure" posts). Shake-up thread: forks optimise the same ~125 public molecules.
  Note for final pick: choose 2 finals that are robust (offline judge on held-out + LB), not public-max only.
- Forum ceiling guesses: 0.55-0.65 depending on class-3 share (122nd place); one estimate 0.76 analytical.

### T1. TESTED LOCALLY: structure-space kNN smoothing of deep scores (GEMS seed-consensus / MS-AGG neighbourhood) - NO-GO
- Script research/web1208/knn_smooth.py on deep score files (analysis/deepseek/work/r8_full, r8_tims_scores_300,
  r5_scores_300; 109 truth-present queries). s' = z(cp)+z(v11) + lam * mean z of k nearest pool neighbours (Morgan2).
- md5 split: base test 0.493; best-on-fit (lam .2, k 1) test 0.441; fit-selected jitter test mean 0.480 (p95 0.493).
  Top-1 45 -> 44 of 109. Smoothing HURTS. High-scoring neighbours do not vouch for the truth. Closed.

### W5. Participant GitHub repos (8 read) - nothing new. gnshx repo lists the public 0.42-0.48 line (known).
### W6. Models with weights (2026 check)
- ICEBERG MassSpecGym weights (ms-pred, 2025-10) = what we have. MARASON (ICEBERG + retrieval, ICML 2025): code in
  coleygroup/ms-pred, NIST-trained numbers only, no MSG checkpoint found (KNOWN 11-0x).
- harrylau/msms-models (HF): ICEBERG ckpts + "MIST 4M-aug" (MIST trained on GLACIER-simulated spectra of 3.9M mols;
  leak-free MSG Hit@1 40.3 vs MIST 9.6). KNOWN since 11-04, never LB-tested; mixed licences.
- SpecBridge (HassounLab): KNOWN, closed 11-08. FLARE: no public weights found.
- NEW names, not checked deeper: "UltraMS" foundation model (bioRxiv 10.64898/2026.11.14.766667; claims substructure-
  level isomer evidence, 16x support ratio), "Separability is not alignability" (arXiv 2610.37979), FACET formula
  scoring (arXiv 2611.01352). Formula is not our bottleneck (wrong formula 2%, absent.md).

### T2. TESTED LOCALLY: are test-pipeline spectra chimeric/noisy? (script research/web1208/unexplained.py) - NO-GO
- Share of MS2 intensity NOT explained by any sub-formula of the true formula (+-1 H, 10 ppm), [M+H]+:
  enveda-np-examples (same pipeline as hidden test) mean 0.048 / median 0.037; enveda-180 0.044 / 0.028;
  GNPS spectra of the SAME 250 molecules 0.150 / 0.030. Enveda spectra are CLEAN. A formula-consistency peak filter
  (chimera removal) has no basis on this test. Closed.

### T3. NEW LEAD (tested locally, small n): COCONUT-first deep pool  *** top lead of this pass ***
Facts measured (scripts in research/web1208/):
- 250 enveda-np-examples (same pipeline as hidden test): truth in COCONUT-2026 93.2%. Same-mass (+-2 ppm) window
  size: COCONUT median 32.5 (p90 135, max 383) vs PubChem tier median 1,810 (p90 8,945) -> ~51x smaller.
  COCONUT same-FORMULA pool (5 ppm + formula): median 32.5, p90 135, max 383; 55% of NP truths have >25 COCONUT isomers
  (so a truth can fall out of the 25 even though it is in the pool).
- p531dp (deep_cell.py) uses the PubChem tier with an md5 window cap (20,000 rows) and a sanpier top-500 prefilter;
  it has NO COCONUT priority. R8_TIMS/R9 validation queries were 0/104 in COCONUT (Enamine enveda-180), so the deep-stage
  benches never measured NP truths.
- Existing deep score files, COCONUT-truth queries: rank of truth among COCONUT-only candidates vs full pool:
  r5 (21 q): top1 0.38 -> 0.76, top3 0.67 -> 0.86; r8_full (14 q): top1 0.43 -> 0.86, top3 0.64 -> 0.93.
- Full COCONUT same-formula pools, 36 leak-clean external queries (r5 clean150, deployed e160 checkpoints,
  research/web1208/coco_eval.py): e160 weights (0.48 CP, 0.22 V11, 0.16 V10, 0.14 V9) top1 0.78, top3 0.86, top25 1.00;
  pools >25 (n=10): top1 0.70 vs random 0.00, top25 1.00 vs 0.50. sanpier alone top1 0.44 (pools>25: 0.10).
- Cost: ~58 candidates per molecule (209 NP queries, 12,182 cands). CP+V11 only ~0.11 s/cand CPU -> 400 mols ~40 min
  single core; V10 adds ~0.3 s/cand.
Idea for a notebook (p531dp v4 or separate cell): for each molecule, leader formula -> ALL COCONUT-2026 same-formula
structures not in the shipped 25 (no cap, no sanpier filter) -> e160-weighted z of CP, V11 (V10/V9 if time) -> top-1..3
outsiders inserted per R8_SLOTS policy (ranks 2/4/6, rank 1 kept). Or: in p531dp, let COCONUT keys bypass the
window cap and the sanpier filter. Risk: unknown share of hidden absent truths that are in COCONUT (class-3 truths are
not); a COCONUT insert that is wrong only shifts ranks 2-6 down by one.
PENDING: leak-free run on 209 enveda-np-examples held out of TimNP-CV-500 (all best_validation checkpoints,
research/web1208/np_score.py -> analysis/deepseek/work/web1208_np_scores.pkl).

### W7. "Separability is not alignability" (arXiv 2610.37979, autonlab, code github.com/autonlab/msms-retrieval)
- Models trained with candidate (hard-negative) objectives learn a SPECTRUM-BLIND prior over candidates: ranking by the
  candidate's mean score over training spectra (no query) keeps MRR 0.147-0.169 of 0.211-0.303. Score = prior + PMI.
- Our CP (16 same-formula hard negatives) and V11 (isomer cross) are candidate-trained -> they carry a train-set prior.
  Hidden truths are "uncharacterised" NPs, so a train-shaped prior may push them down. Inference fix to test:
  z(score) - a * z(blind prior), blind prior = mean score of the candidate against real spectra of OTHER same-formula
  molecules. Test script: research/web1208/prior_sub.py (runs after the NP scoring job).
- UltraMS (bioRxiv 2026.11.14.766667) and TIMS-Bench: bioRxiv refuses bots (403); read by hand if wanted.

### W8. Board-measured facts from public notebooks pulled today (ref_notebooks/1208b/*_md.txt)
- guiwuer kz550apex-sov (= ishankarnick VT notes): "weak group" (no library match >0.825, no ExtLib change, positive
  only) held 0.127 of the 0.500 score. REVERSING their lists dropped the group to 0.006; rank-1 hits sent to rank 25
  explain 0.005 -> in the weak group the truth is at RANK 1 OR ABSENT; ranks 2-25 carry ~0.
  => Deep-stage inserts into weak-group lists cost ~nothing: no present truth sits at ranks 2-25 to be displaced.
     There, fill ranks 2..k+1 (not only 2/4/6) with the best deep outsiders. Outside the weak group keep the 2/4/6 policy.
  VT tier's own top 25 scored 0.000 in the weak group; network-neighbour or LOTUS ordering of the tier also 0.000.
- banany338 0.531 explained: C2 cap 20 = 0.531 (tie, same as our c30). v2 tests lib guard 0.825 -> 0.70 (pending).
  Rerun of the 0.531 notebook takes 6.5-8 h -> a deep stage gated at start <= 7.6 h will often SKIP. Cheap deep pools
  (COCONUT, ~58 cands/mol) matter for this reason.
- The six-scorer fusion only rescores same-formula candidates ALREADY in the top 25 -> COCONUT same-formula outsiders
  never get V-model scores in p531s.
- mohammedhasanabdulla log: every gain came from copying a stronger base; knob tweaks +-0.002 = noise; local CV on the
  250 np-examples leaks via external libraries (0.887 local vs 0.514 LB).
- Probe technique worth copying: score decomposition by group via list reversal (one submission tells how much of the
  score a group holds and whether its truths sit at rank 1 or in 2-25).

### T4. Deployable spec for the COCONUT lead (no new dataset needed)
- p531s already attaches ahmedberatozer/casmi26-v2-pool: pool_meta.parquet has key, smiles, FORMULA, src
  (src 2 = COCONUT 436,515; src 3 = COCONUT-2026 add-on 25,746; src 1 = train 248,440). COCONUT same-formula pool =
  pool_meta[(src >= 2) & (formula == leader formula)] -> no RDKit formula pass, no new dataset.
- Reuse deep_cell.py plumbing (_dp_score arms cp, v11; spawn workers) with this pool instead of _dp_window + sanpier.
- Slot policy from the board probe (W8): weak-group lists (cell_38 _weak_group: lib < 0.825, ExtLib kept rank 1,
  positive only) -> keep rank 1, give ranks 2..K+1 to the best COCONUT outsiders (K ~10), old ranks 2.. after them.
  Non-weak lists -> no insert, or rank 2/4/6 only with a high margin (their truth is in the top 2 already).
- Expected downside when wrong: weak ranks 2-25 hold ~0.001 (ishankarnick probe) -> about -0.001.
- Time: score early. Candidate pools need only the leader FORMULA; a version that needs no pipeline output: per
  molecule use test.parquet precursor_mz + adduct -> neutral mass -> COCONUT rows within 5 ppm (all formulas,
  median ~33) and score them in a background process from the start of the run; the last cell only merges.
- This is also the decisive BOARD PROBE for the deep-recall question: if weak-group truths are COCONUT NPs the score
  jumps; if they are class 3 the score stays ~flat (loss <= 0.001). Either answer tells whether to push p531dp.

### T5. TESTED: blind-prior subtraction (W7 idea) on leak-free NP COCONUT pools - NO-GO
- research/web1208/prior_sub.py + prior_eval.py; 60 np-example queries (pool median 46), prior = mean z-score of each
  candidate against 3 real spectra of OTHER same-formula train molecules (best_validation CP / V11).
- MRR (all 60): CP 0.415 -> 0.443 at a=0.5 (fit-chosen a=0.2: test 0.432 vs a0 0.398; jitter control test 0.423,
  p95 0.474 -> not above noise). V11 and CP+V11: best a = 0 (subtraction only hurts). Closed.

### T3 RESULT (2026-12-09): COCONUT pool, leak-free, all 209 held-out enveda-np-examples - GO for the scorer
- best_validation checkpoints (TimNP-CV-500 held out), pools = all COCONUT-2026 same-formula structures (median 34,
  mean 58, 55% > 25). research/web1208/coco_eval.py on analysis/deepseek/work/web1208_np_scores.pkl:
  | arm | top1 | top3 | top25 | MRR | pools>25 top1/top3/top25 |
  | e160 weights | .373 | .656 | .952 | .553 | .217/.513/.913 |
  | V10 alone | .445 | .722 | .928 | .601 | .270/.591/.870 |
  | CP+V11 | .321 | .589 | .947 | .499 | .157/.391/.904 |
  | sanpier | .225 | .421 | .837 | .368 | .070/.226/.704 |
  | random | .048 | .158 | .617 | .155 | 0/0/.304 |
- V10 is the strongest single scorer on NP pools (p531dp uses only CP+V11). Pools are small, so V10 (0.3 s/cand)
  is affordable: ~58 cands x 0.5 s = ~30 s/molecule single core for all four.
- Caveat: np-examples are KNOWN NPs with library spectra elsewhere; the hidden absent truths are harder.

## 2026-12-09 (day 2)
### Board fact: p531dp = 0.518 (-0.013). Deep outsiders at ranks 2/4/6 on ALL lists with lib < 0.825 lose.
Reading with W8: outside the weak group the truth is usually at rank 1-2, so an insert at rank 2 pushes a present
truth 2->3 (-0.17 each, ~-0.0013 on the public board); -0.013 ~ 10 such pushes with ~0 rescues.
=> Any deep insert must be limited to the WEAK group (cell_38 _weak_group), where ranks 2-25 hold ~0.001.
   Weak-only probe cost <= ~0.001; it alone answers "are absent weak truths rescuable".

### T6. Insert value and scorer weights on 209 leak-free NP COCONUT pools (research/web1208/coco_weights.py)
- Value of inserting the pool order at ranks 2..26 behind a kept (wrong) rank 1 = mean 1/(r+1):
  e160 weights 0.320 (test 0.310), V10 alone 0.337 (0.325), fit-best 0.25 CP + 1.0 V10: 0.343 (test 0.330);
  jitter control on e160 test mean 0.307, p95 0.310 -> V10-led order is a real gain.
- So per rescued weak molecule ~ +0.33 MRR. If K weak absent truths are COCONUT NPs: public gain ~ 0.33*K/125.
- V10 dominates on NP pools; p531dp used CP + V11 only (V10 left out for speed).

### T7. Running: leak-free REALISTIC-list bench. v69-fair final top-25 lists (old pipeline, 234 NP mols) contain 195
of the 209 held-out molecules; scoring all 4,872 list members with best_validation V-models
(analysis/deepseek/work/web1208_v69_scores.pkl) to test rank-1 swap rules (4/4 agree, V10-led, margins) and
ranks 2-25 reweighting with md5 split + jitter control.

### T8. NEW IDEA (sim-tested): demote a rank-1 leader that is NOT in COCONUT
- v69-fair NP sim lists (234 mols, old pipeline): leader in COCONUT (pool_meta src>=2): right leaders 98.9%,
  wrong leaders 82.3%. Wrong leader has the truth's formula 95.7% of the time.
- Rule: if the leader is not in COCONUT and a COCONUT structure is in the list, the best-ranked COCONUT structure
  becomes rank 1, old leader rank 2. Fires 26/234: new leader right 17, old leader was right 1.
  MRR 0.621 -> 0.659 (+0.038).
- BIG CAVEAT: sim truths are np-examples, 99.6% in COCONUT by construction. Hidden class-3 truths are not in COCONUT,
  and the VT tier (+0.004 on board) can put virtual (non-COCONUT) structures at rank 1 -> this rule would undo them.
  Board history: soft NP-occurrence priors hurt (LOTUS/NPAtlas +2 pop: -0.010). Old board probes: COCONUT-only
  list 0.236, PubChem-only 0.037, generated-only 0.015 -> truths sit mostly in COCONUT.
- Board-test only as a probe; log how many lists fire and which source the demoted leaders came from (VT / PubChem /
  analog / generated). Variant to prefer: fire only when the demoted leader is NOT a VT insert.
- T8 detail: the 26 non-COCONUT sim leaders: 18 are not in the 710k pool at all (PubChem-only / generated), all 18
  wrong; 8 are train structures (pool src 1), 7 wrong, 1 right. Hidden class-1 truths ARE train structures, so the safe
  variant demotes only leaders NOT IN THE 710k POOL (pool_meta key missing), with lib < 0.825, and not a VT insert
  (leader differs from submission_before_vt.csv rank 1 -> skip). Files exist in p531s: submission_before_vt.csv.

### Board tests built 2026-12-09 (watcher: kaggle/tools/after_two.sh, log .overnight/after2.log)
- kaggle/p531co = p531dp4 with cell 42 from research/web1208/deep_cell_coco.py (built by make_coco_cell.py +
  build_nbs.py): DP_SRC 'coco' (pool_meta src>=2, same formula as leader), CP+V11, WEAK group only (rerun), outsiders
  at ranks 2-11, lib guard 0.825. Local smoke: 8/8 scored, 0 errors, ~1.7 s/molecule CPU. Not in it: V10 (T6 best).
- kaggle/p531nl = p531s + cell 42 from research/web1208/nl_cell.py: leader not in the 710k pool, lib < 0.825, same
  rank 1 as submission_before_vt.csv -> best-ranked same-formula COCONUT member to rank 1, old leader rank 2.
  Sim (v69-fair): 16 fires, 10 rescued, 0 right leaders lost, +0.025. Audit nl_audit.json (fire counts by reason).
- Watcher (user chose co2 over co, 12-09) waits for p531dpt + p531dvt, pushes p531co2 + p531nl (p531co NOT pushed), checks the commit audit, submits v1 (retries hourly
  if the daily limit is hit).

### T7 RESULT: rescoring real pipeline lists with the 4 V-scorers = NO-GO (research/web1208/v69_rules.py)
- 195 leak-free NP molecules, old-pipeline (v69-fair) top-25 lists, truth in list 99%. Pipeline order MRR 0.615
  (test half 0.588). Full rerank by e160 z-sum 0.346 (jitter control 0.350): the scorers alone are FAR weaker than
  the pipeline order (library/analog/vote evidence). KEEP1 + rerank 2-25: 0.522 (loss). Consensus rank-1 swap (all
  of CP, V11, V10 prefer j over the leader, margin 1): all 0.616 vs 0.615 = no gain.
- Meaning: never let scorer-only order replace pipeline order inside a list. Scorer order is only worth using where
  the pipeline has nothing (weak-group ranks 2-25, which hold ~0.001) -> consistent with p531co design.
- p531co pricing (209 NP COCONUT pools, value per weak molecule whose truth is absent, slots 2-11 = 1/rank):
  CP+V11 (shipped) 0.288, e160 0.316, V10 0.333, 0.25 CP + V10 0.339. If p531co gains on the board, a V10-led
  p531co2 adds ~+18% of that gain (about +0.004 if ~10 public weak truths are rescued). Build it only after p531co scores.
- BUILT, NOT PUSHED: kaggle/p531co2 = p531co with V10 (mean of best_validation + final seeds) and decision
  0.25 z(CP) + z(V10) (research/web1208/deep_cell_coco2.py via make_coco2_cell.py; build_nbs.py). Check:
  check_v10_cell.py corr 0.99-1.00 vs offline V10; local smoke 6/6 scored, 0 errors, n_v10_ok 6, ~20 s/molecule CPU.
  A V10 failure returns NaN -> decision falls back to 0.25 z(CP) (no crash).

### T9. List centrality (MS-AGG "neighbourhood" signal) for ranks 1-5 = NO-GO (research/web1208/central.py)
- v66-sim leak-free final lists (688 with truth): score = -log(rank) + a * z(rank-weighted Tanimoto to the rest of the
  list), top 5 only. All: fit-best a 0.3 test -0.002 (jitter p95 0.000). Opposite signs by source: np +0.042
  [+0.012,+0.072] at a 0.5, e180 -0.036 [-0.059,-0.014]. No fair gate separates them (leader Fsp3, O>N, nN==0: all CIs
  cross 0). The np gain may come from the known np leak in the sim (engine rankers saw np-examples). Closed.
- ARTIFACT FOUND (affects T8 / p531nl): in the sim, truths are ALWAYS pool members (pool src 1 = 370, src 3 = 320,
  never src 2 or outside the pool). So "18/18 non-pool leaders wrong" is guaranteed by construction, not evidence.
  Also: pool_meta np_likeness is finite only for src 2, so any np_likeness gate on sim selects wrong leaders (fake
  +0.16..+0.20). p531nl's real value depends on how many hidden truths lie outside the 710k pool (PubChem-only and
  class-3); its board result is the only measure. Class-3 derived leaders are exactly what nl demotes.
- 12-10 00:55Z: p531co2 + p531nl GPU commits COMPLETE (pushed 12-09 20:41Z). co2 dp_audit clean: 12/12 scored on
  cuda:0+cuda:1, n_v10_ok 12, 0 errors, 1.9 s/molecule. Auto-submit was blocked by the permission check -> co2 NOT
  submitted. User: p531nl = CPU test only, no submit; watcher stopped; kaggle/p531nl-cpu (make_cpu_kernel.py) pushed
  v1. nl_audit.json not yet seen in the GPU commit output (CLI 429 rate limit) -> check before trusting the cell.
