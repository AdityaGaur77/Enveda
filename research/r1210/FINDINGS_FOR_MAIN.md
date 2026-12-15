# Research-helper findings (session "Project research and scoring analysis"), 2026-12-08 .. 12-10
One page for the main session. Full detail: research/WEB_RESEARCH_2026-12-08.md (W1-W8, T1-T9),
research/r1210/ROUND_2026-12-10.md (T10-T11). Scripts: research/web1208/*.py.

## Board state I know (12-10 ~01Z)
- Best 0.531 (p531s / p531c30). p531dp 0.518. PENDING: p531dpt, p531dvt, p531xe, p531xn.
- Top LB 0.578; gold line ~0.545-0.548; best public notebook still 0.531 (all sanpier forks). research/r1210/lb.txt

## Notebooks I built (none submitted by me)
| notebook | what | state | action for main |
|---|---|---|---|
| kaggle/p531co2 | p531dp4 + COCONUT same-formula pool (src>=2), decision 0.25 z(CP)+z(V10), WEAK group only, ranks 2-11 | GPU commit v1 COMPLETE, dp_audit clean (12/12 scored, n_v10_ok 12, 0 err, 1.9 s/mol) | Submit if wanted (my submit was blocked): `kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k ditygr/casmi26-p531co2 -v 1 -f submission.csv -m "p531co2 [GPU]: COCONUT pool deep stage (0.25 CP + V10), weak group only, ranks 2-11"` |
| kaggle/p531nl | p531s + demote a rank-1 leader NOT in the 710k pool (lib<0.825, not a VT insert) -> best same-formula COCONUT member to rank 1 | GPU commit COMPLETE; user said CPU test only, NO submit | nl_audit.json not yet read (Kaggle 429). Do not submit: sim evidence is an artifact (see T9) |
| kaggle/p531nl-cpu | CPU twin (make_cpu_kernel.py) | pushed v1 | read nl_audit.json when the API allows |
| kaggle/p531co | CP+V11 version of co2 | built, never pushed | superseded by co2 |
Watcher kaggle/tools/after_two.sh: KILLED (user request). Nothing of mine is running.

## Results (GO / NO-GO)
- T3 GO (scorer only): on 209 leak-free NP COCONUT same-formula pools, V10 is the best single scorer
  (MRR .601 vs CP+V11 .499, sanpier .368). Basis of p531co2.
- T6: value of a weak-list fill at ranks 2-11 per absent-truth molecule: 0.25 CP + V10 = 0.339 (true e160
  weights 0.334, CP+V11 0.288). Jitter control 0.307 -> V10-led order is real. Board gain = 0.33 x (weak public
  truths that are COCONUT NPs) / 124. Caveat (other session): random-molecule rescue estimates ran high before.
- Board reading of p531dp -0.013: inserts outside the weak group push present truths 2->3. Any insert = weak group only.
- T1 NO-GO kNN smoothing of deep scores. T2 NO-GO chimeric-spectrum check. T5 NO-GO blind-prior subtraction.
- T7 NO-GO: rescoring real pipeline top-25 with the 4 V-scorers: pipeline order 0.615, full rerank 0.346,
  KEEP1+rerank 0.522, consensus rank-1 swap 0.616 (= no gain). Never let scorer-only order replace pipeline order.
- T8 -> p531nl: looked +0.025..+0.038 on sim, BUT T9 found a sim ARTIFACT: sim truths are always pool members
  (src 1/3), never outside the pool, never src 2. "Non-pool leaders are wrong" is true by construction there.
  pool_meta np_likeness is finite only for src 2 -> any np_likeness gate is fake on the sim. Do not trust sim
  numbers for any pool-membership or NP-likeness rule.
- T9 NO-GO list centrality (rank-weighted Tanimoto) for ranks 1-5: all-lists test -0.002; np +0.042 vs e180 -0.036,
  no fair gate separates them.
- T10 NO-GO swap arm b (C2_ARM 'b', ICE-covered lists): p531s commit audit fires on 5 of 11 covered lists, and
  11 of 12 commit leaders are RIGHT (truths matched from train, research/r1210/visible_truth.pkl). Do not probe.
- T11 closed: "one answer per compound" (400 visible molecules = 400 distinct truths) is already stage 35 UNIQ;
  uniqpost re-run tied 0.509 on 11-28.
- Correction: my T6/T7 "e160" arm had the weights in the wrong order (true: V10 .48, V9 .22, CP .16, V11 .14).
  Rechecked: conclusions unchanged.

## Web / forum facts (12-08 .. 12-10)
- Top 3 teams: no disclosure. SpectraAI (10th, 0.558): public 0.531 stack + own forward MS/MS model
  (MassSpecGym pretrain, train.parquet fine-tune) - only named gap vs our stack; our past fine-tunes never moved the board.
- Halley ISDB-LOTUS Zenodo link (14515003) = unrelated record: LLM-written post, ignore.
- test.parquet has no RT / CCS columns (rechecked).
- New Kaggle assets named in disclosures, NOT yet checked: kingdamon/casmi26-wsp-spectrum-embedder,
  sid0sid/casmi26-v15-assets, aideesis/casmi26-dn-model-v1, dennis6886/casmi26-candidate-rank-stability.

## What I would do next (ranked)
1. Submit p531co2 (clean audit, cost <= ~0.001 by design, weak group only).
2. Wait for dpt/dvt/xe/xn. If dvt or co2 gains, fill weak-list ranks 12-25 the same way.
3. Final picks: p531s + one variant with a real reason (co2 if it does not lose).

## Update from research session 0f90dc (12-10 ~02:30Z, see HANDOFF + research/RESEARCH_2026-12-09.md s8)
- aideesis dn-model: NO-GO (0/64 exact). sid0sid DreaMS-NP: SKIP (no loader). Still unchecked: kingdamon wsp, dennis6886.
- Medal math: gold 0.546 (rank 24); silver/bronze line 0.531 with 1,301 teams tied -> plain copy = no medal.
- kaggle/p531co3 (co2 with slots 2-25) built by 0f90dc, not pushed.

## 12-10 ~03Z: last two disclosure assets (notebooks pulled to ref_notebooks/1210/)
- dennis6886/casmi26-candidate-rank-stability = jnliang e160 0.526 with retrieval-neighbour cap 8 -> 12 (NB12).
  Already in our p531s base. Nothing new.
- dennis6886/casmi26-parent-spectrum-reranking = v66ag (0.517) + keep top 4, restore earlier retrieval candidates
  in ranks 5-25 (offline +0.006). Tail-only change on an old base; tail changes tie on the board. SKIP.
- kingdamon WSP dual encoder (cycle 8) = Conv1D spectrum encoder + ECFP4, soft fusion over the whole list
  (beta 0.28) on a 0.436 base. Its weight dataset is private (403). Whole-list rerank = the T7 NO-GO shape. SKIP.
- WARNING for r12_ablate knob 2 (swap arm b): my T10 says NO. On the commit run arm b fires on 5/11 covered lists
  while 11/12 commit leaders are right. Do not spend a slot on it.
