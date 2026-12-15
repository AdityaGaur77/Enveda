# R10_POLICY details — end-to-end policy test of the p531dp deep outsider insertion

Main report: analysis/deepseek/r10_policy.md. Scripts (analysis/deepseek/r10_policy/):
prep_keys.py + prep_keys2000.py (tc-key cache), measure_policy.py (frozen primary protocol),
supplement.py (sensitivities), diagnose.py (mechanism), wrong_formula.py + wrong_formula_judge.py.
Inputs (read-only): work/r5_scores_300.pkl (150 queries x depth-300 scored same-formula pool prefix,
V10/V9/CP/V11/san all finite), work/r8_full.pkl (depth-2000, cp/v11/san), work/r5_queries.parquet,
r5bench lists_npc.json + mols_npc.parquet + judge_meta.parquet, the shared r5bench keys_cache.
No kaggle/ or HANDOFF.md edits; nothing pushed or submitted; max 2 python workers.

## Frozen protocol (set before any R10 dMRR was computed)

- Universe: the 125 r5_scores_300 queries with scored prefix >= 26 (25-list + >=1 outsider); 38 have
  the truth in the scored prefix ("in-prefix", proxy reach .304). md5(qk) halves: 67 fit / 58 test.
- Truth identity: the qk pool row (measured: its tc-key equals the tc-key of the query truth smiles;
  exactly 1 tc-sibling per pool; no raw->tc merges — pool_tckeys.json, 31,759 smiles keyed, 0 None).
- Proxy list builder: e160 blind fusion over the scored prefix, .48 z(v10) + .22 z(v9) + .16 z(cp)
  + .14 z(v11) (z = deep-cell _dp_z). The real 0.531 list is built by a stack that includes this
  fusion with GL/ICE/pop/analog around it — the fusion-only builder is the closest leak-free proxy.
- Configurations: present = [truth] + builder top-24 of the rest (member SET fixed across ranks);
  absent = builder top-25 excluding the truth.
- Deep stage = exact deep_cell replication: outsiders = scored prefix minus list members (tc-key);
  CP-top-100 (DP_DEPTH=100, NaN -> -inf, stable ties); z-set = list + those 100; s = dpz(cp)+dpz(v11);
  acceptance by descending s, skipping list tc-keys; slots inserted sequentially, list truncated to 25;
  beat-all bar = max s over list ranks 2-25; KEEP1 = top-24 by s among (members 2-25 u CP-top-100),
  rank 1 kept, ties member-first.
- dMRR: present strata measured by fiat placement (the member set is rank-invariant, verified per
  query; r=1 keeps rank 1 under every policy -> 0), strata = hidden mix .490/.0846/.0331/.392
  (budget.md s1 = the task's .49/.085/.033/.39); within 2-5: {2:71/123, 3:34/123, 4:9/123, 5:9/123}
  (an_gold s2); within 6-25: r8's fitted shape (w=1/(r-5)^exp, band mean-RR <= .121). Absent:
  rescue RR = 1/slot if the truth is accepted else 0, averaged over all 125 queries (the reach is
  inside the average) and reported twice: proxy reach (.304) and board reach Q=.865 (r8/task).
- Inference: cluster bootstrap over the 125 queries, 10k draws rng(0); md5 fit/test halves.

## Controls

- Control A (primary, the rule's null): random deep signal — CP-top-100 selection and fused z both
  iid random per draw (rng(7), 120 draws), same slots/gates/truncation, fit-selected within the
  5-arm family. all med −0.00166, p90 +0.00131 (test med −0.00345, p90 +0.00193). Fit-wins:
  ranks35 119/120, slots246 1/120. EVERY arm beats it by ~50x.
- Control B (stability, reported): 2%-of-prefix-sd gaussian jitter on all five scorer raws, whole
  pipeline re-run per draw (120 draws). all med +0.09605, p90 +0.09754 — the arms TIE it: the deep
  signal survives 2% noise, so this control measures stability, not a null, and cannot be "beaten"
  by a real signal. The ideas3 +0.003 tie-convexity artefact cannot arise (no ties in the deep z).

## Arm table (end-to-end dMRR per hidden molecule; board reach Q=.865)

| arm | fires/inserts (present, in-prefix) | rescue \| in-prefix | d(2-5) | d(6-25) | e2e proxy reach | e2e board reach [CI] | fit | test |
|---|---|---|---|---|---|---|---|---|
| slots246 shipped | 3.00 | .3246 (29/38) | −.14639 | −.02629 | +.02542 [+.0129,+.0390] | **+.09680** [+.0735,+.1191] | +.10310 | +.09170 |
| rank2 | 1.00 | .2763 (21/38) | −.12534 | −.01045 | +.02198 [+.0094,+.0361] | +.08274 [+.0552,+.1095] | +.08878 | +.07786 |
| ranks35 | 2.00 | .2158 (27/38) | −.03331 | −.01904 | +.02227 [+.0139,+.0315] | +.06972 [+.0534,+.0854] | +.07102 | +.06867 |
| beatall gate | 0.08 | .1776 (14/38) | −.00990 | −.00083 | +.02030 [+.0101,+.0317] | +.05937 [+.0338,+.0859] | +.05984 | +.05899 |
| KEEP1 2-25 | n/a (rerank) | .2703 (35/38) | −.14384 | +.17627 | +.02588 [+.0094,+.0427] | +.08532 [+.0572,+.1130] | +.09444 | +.07794 |

Reach sensitivity (e2e = a·Q − b, a = .392·rescue|ip, b = mix-weighted present loss):
slots246 break-even Q = .104 (Q .665 -> +.0714, Q .5 -> +.0504); rank2 .101; ranks35 .041;
beatall .012; KEEP1 .060. The measured proxy reach itself is .304; the board value (r8/task) .865;
a conservative PubChem-window + sanpier-500 estimate is ~.66-.91 (absent.md .911 in-window; the
sanpier-500 retention for the 54% of molecules whose window pool exceeds 500 is unmeasured).

## Mechanism (diagnose.py)

- CP-top-100 prefilter survival given in-prefix: 38/38 = 1.000 — the prefilter is not the
  bottleneck; the fused-rank competition is.
- Rescue slot distribution (absent, in-prefix): slots246 rescues 29/38 (.763): 21 at rank 2,
  6 at rank 4, 2 at rank 6. rank2: 21/38. ranks35: 27/38 (21 at 3, 6 at 5). beatall: 14/38
  (the gate fires on 8% of present configs — the fusion-top members are hard to beat).
  KEEP1 "rescues" 35/38 (.921) but at deep union ranks (13 at 2, then 3..23) -> lower mean RR.
- KEEP1 present truth new rank: 13/38 at 2, but 10 demoted to 5+, 3 CUT from the list entirely
  (eviction) -> d(2-5) −.144, wiping most of its absent edge; slots246 keeps present losses lower
  (displacement ≤ 3 ranks, eviction only past 25).
- slots246 accepted-insert count = 3 on every in-prefix present query (no gate -> always full).

## Sensitivities (supplement.py)

- sanpier builder (weak members): slots246 +.07449, keep1 +.07689, rank2 +.06490, ranks35 +.05069,
  beatall +.04739 — signs unchanged, gains ~20% lower.
- uniform 6-25 band: slots246 +.09695 (vs +.09680) — band shape immaterial.
- depth-2000 outsider pool (r8_full, 44 shared queries passing the prefix>=26 filter, 33 in-prefix,
  reach .75, same builder lists): slots246 rescue|ip .2121 (vs .3246 at depth 300), e2e_board
  +.05867; keep1 +.06439; rank2 +.05070; ranks35 +.04176; beatall +.04098. A deeper outsider pool
  dilutes the CP-100 funnel and the fused competition, so rescue|in-pool falls — the board pool
  (PubChem-only, median 642, capped 500 after sanpier-500) sits between the 300 and 2000 proxies;
  rescue|in-pool is bracketed [0.21, 0.33] and every arm stays positive. Present losses are
  depth-invariant for the slots policies (3 inserts always; d25 identical) but the beatall gate
  fires more against a deeper pool (d25 −.068 vs −.010).

## Wrong-leader-formula case (task item 3)

- R5-query proxy: rate 0 by construction (pools are same-formula-as-truth; the leader is a pool
  member) — the channel is invisible there.
- bench_npc composite lists: 0/1001 guard-passing molecules — but bench candidate sets are
  same-formula by construction, so this is not independent evidence either.
- v69-fair judge REAL shipped lists (118 molecules with keys): overall rate .042; band r1 0/49,
  2-5 4/63 (.063), 6-25 1/6; the judge subset has no absent truths (n=0), so the wrong-formula x
  absent interaction is unmeasured; judge absent-bucket molecules would add reach-limited risk.
- Cost (shipped slots246, k=3 inserts): a wrong-formula present molecule loses the band's mean
  displacement dMRR (−.146 at 2-5, −.026 at 6-25); mix-weighted with the judge rates:
  extra present loss ≈ −.0008; unreachable absent rescue ≤ −.005 (using the 4.2% overall rate as
  the absent-band bound). Total ≤ −.006 against +.0968 — a ≤6% haircut, not a sign flip.

## Caveats

- The proxy builder (fusion over a 300-prefix) is weaker than the real 0.531 stack; the
  sanpier-builder sensitivity brackets the weak-member direction (−20%), and stronger members would
  raise the gain (fewer accepts, less displacement, higher rescue bar).
- E[rescue | truth in pool] is assumed transferable from the 300-prefix to the board's
  sanpier-500 + CP-100 funnel (the prefilter survival measured 1.00 here; r9's CP-100 retention
  .854 refers to deep-top-1 retention, a different quantity).
- The rescue|in-prefix is measured on 38 queries; the bootstrap CIs reflect that n.
- timsTOF transfer remains unconfirmed (r8_tims NO-GO as a stress test: underpowered,
  selection-leaked); this proxy is GNPS/MassBank LC-QTOF/qTof/QFT.
- On the real board the deep pool is PubChem-only; the proxy pool adds casmi26-v2-pool and COCONUT
  rows (broader), which can only inflate the proxy's outsider competition, i.e. the rescue here is
  if anything optimistic per-pool.
