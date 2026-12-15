DONE — 2026-12-05

# AN_SWAP — does the GLACIER rank-2 -> rank-1 swap hold on molecules GLACIER never saw?

**No.** On bench_npc (1,016 MassSpecGym-train-free NP molecules, 655 with GLACIER scores) the antigravity.md idea-1 rule inverts: margin-0 fires 72 (stock) at **W8/L43**, dMRR **−0.0267** CI95 [−0.0374, −0.0168]; fine-tuned ftA fires 90 at **W14/L46**, dMRR **−0.0244** CI95 [−0.0359, −0.0130]. No fit-frozen margin rescues it. The v69-fair +0.0726 was GLACIER train-fold memory, as antigravity_check.md suspected; the 20x-clean bench confirms it. Do not build it in p524 (build recipe + GPU cost documented below anyway, since the task asks).

## Defaults rejected

1. **Fire `gl_2 > gl_1` on the shipped judge blend and report one W/L over all 1,016 molecules.** Rejected because 361/1,016 molecules have no GLACIER scores at all (the denominator would be fiction), and because the rule's second condition has no referent there: on v69-fair the engine-1 preference (`v_rank`) comes from a ranker *distinct* from the fused score's inputs, while collapsing it into "the blend prefers otherwise" makes the rule tautological (see sensitivity 1: 0 fires). Rank1/rank2 are defined on the 655 GL-covered molecules, the population where deployment could fire.
2. **Fit the margin on the whole bench, or read the best cell off the test-half grid.** Rejected because the whole question is out-of-sample validity — the +0.07 died exactly where GLACIER's training fold ended, and tuning the gate on the evaluation set rebuilds that leak one level up. The margin grid was frozen on the md5(mid)-parity fit half (322/333) by the preregistered rule "precision ≥ 0.75 among firing margins, then max fit dMRR, tie -> smallest margin".
3. **Rebuild the p524 composite on the bench (`rerank_multi`, GL_LAM 1.5 + ICE_LAM 1.0) or score ICEBERG to make it identical.** Rejected because bench_npc has no ICEBERG scores and generating them means new GPU scoring outside this task's scope; the composite the project actually ships and trusts on this bench is `z(sc) + 1.0·z(gl) + 1.0·z(pop)` — reproduced to the digit here (MRR 0.649 stock / 0.663 ftA, gl alone 0.509 / 0.552, HANDOFF 2026-11-05). Two sensitivities below show no composite choice can manufacture a positive result.

## Bench and protocol (frozen before the fit half was read)

- `work/r1bench/bench_npc.json`: 1,016 NP molecules from the sanpier holdout, truth + popular + look-alike same-formula rivals. Verified here: **0/1,016 truths in the MassSpecGym train fold** (stock GLACIER's training data; 196 truths sit in other MSG folds, which GLACIER stock did not train on), 1 truth/molecule, truth always in the candidate list. HANDOFF's "655 with GLACIER" confirmed for both stock and ftA.
- Signals: neural FPNet (`scores_neural_best_validation_model_npc.json`, the deployed base-kernel scorer), GLACIER stock, GLACIER ftA, candidate popularity. Fused rank (defines rank1/rank2) = `z(sc) + z(gl) + z(pop)` within molecule, judge.py's missing-GL->min convention; ties broken by smiles, not list position (the bench lists truth first, so index tie-breaks would flatter the rule).
- Engine-1 preference (the `v_rank` analog) = rank by the neural forward score `sc` alone — the FPNet-family list producer, a signal distinct from the GL term, mirroring an_gate_main's engine-1 = FPNet A + newranker.
- Rule: swap fused rank1/rank2 iff `gl[rank2] − gl[rank1] > margin` AND engine-1 ranks rank2 above rank1; both top-2 must be GL-scored. Margin grid {0, .01, .02, .03, .05, .08, .10, .15} frozen on the fit half. dMRR = (W−L)·0.5/n over the GL-covered population; paired bootstrap 95% CI, 10,000 resamples, `default_rng(0)`, molecule level.
- Weak group: 0.524 notebook gate reproduced with lib_max analog = **max neural cosine** (scores index 0, same 0–1 scale as the notebook's library_max) < 0.825, positive-mode spectra only -> 549/655 (83.8%). Note the bench runs "weaker" than the board (cosine quartiles 0.568/0.657/0.736), so the 0.825 line catches more molecules here than the notebook's 270/400. The gate's third part (external library left rank 1 alone) has no bench analog. Max neural `sc` is NOT a valid analog (median 6.6, catches 1 molecule).

## Results

**Margin-0 rule (as proposed in antigravity.md), test half / all:**

| GL tag | fires (all) | W | L | dMRR (all) | CI95 | dMRR (test) | CI95 (test) |
|---|---:|---:|---:|---:|---|---:|---|
| stock | 72 | 8 | 43 | −0.0267 | [−0.0374, −0.0168] | −0.0210 (fires 34, W4/L18) | [−0.0345, −0.0075] |
| ftA | 90 | 14 | 46 | −0.0244 | [−0.0359, −0.0130] | −0.0150 (fires 43, W9/L19) | [−0.0300, +0.0000] |

v69-fair comparison: same rule fired 43/234 at W36/L2 (+0.0726) with 202/234 truths inside GLACIER's train fold; on the 32 MSG-free molecules W6/L1 — a 6:1 reading from 7 events. The clean bench at 20x size says the truth is 1 win per ~5.4 losses (stock).

**Margin grid frozen on the fit half:** no margin met precision ≥ 0.75 (best 0.50 at margin 0.08, 4 fires); the preregistered fallback froze margin 0.08 (flagged). Test half at the frozen margin: stock fires 2, W1/L0, dMRR +0.0015 CI [+0.0000, +0.0045]; ftA fires 6, W3/L2, dMRR +0.0015 CI [−0.0045, +0.0075] — indistinguishable from doing nothing. The full test-half curve is negative through margin 0.05 and only reaches ~0 when the rule stops firing; raising the bar on GLACIER's confidence does not help — among margin-0 fires with GL gap ≥ 0.05, stock is W2/L5 and ftA W5/L7.

**Weak-group split (0.524 gate: lib_max < 0.825, positive-only; 549 mols) — the board gained +0.003 by UNdoing ICE+GL here, and the swap pushes the same losing direction:**

| GL tag | arm | fires | W | L | dMRR |
|---|---|---:|---:|---:|---:|
| stock | margin 0, weak | 64 | 7 | 37 | −0.0273 |
| stock | margin 0, strong (106 mols) | 8 | 1 | 6 | −0.0236 |
| ftA | margin 0, weak | 78 | 8 | 44 | −0.0328 |
| ftA | margin 0, strong | 12 | 6 | 2 | +0.0189 (test: fires 3, W3/L0, +0.0300 CI [+0.0000, +0.0700]) |

The only positive pocket anywhere is ftA on strong molecules — 3 test-half fires. That is not evidence; the fit half pointed the other way (fit fires at frozen margin: W1/L2).

**Sensitivities (both structurally empty, 0 fires on fit and test):** engine-1 = `z(sc)+z(pop)` (the exact positive part of the fused score) — if engine-1 and GL both prefer rank2, the fused score already ranks it first, so the rule can never fire; fused without pop (`z(sc)+z(gl)`) — same contradiction. On this bench the swap rule has content only when a *third* signal defends rank1 against GL+engine-1, and on unseen molecules that defense wins 43:8 (stock) / 46:14 (ftA). That is the mechanism of the failure, not a weight artifact: the composite choice cannot turn it positive.

## Why v69-fair said yes and the bench says no

On v69-fair, GLACIER had memorized the answer: 202/234 truths were in its train fold, so "GLACIER prefers rank2" was close to "GLACIER recognizes the truth", and overriding the fusion with it won 36:2. On bench_npc GLACIER has seen none of the molecules; its top-2 preference carries no truth signal beyond what the neural scorer and popularity already encoded, and as a tie-breaker it is actively wrong. antigravity_check.md's verdict ("direction holds on a tiny clean set; not solid") is now settled in the negative direction at 20x the sample.

## How it would be built in kaggle/p524 (documentation only — do not build)

Everything the rule needs already exists in **cell 40** (`icegl2`, "Forward MS/MS Isomer Fusion v2"):

- Rank-1/rank-2 GLACIER scores: `_gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir='/kaggle/working/gl_work', device=_dev, budget_s=_b≈1500, site=_FW_SITE, wheels=...)` returns `{mid: {smiles: score}}` for every candidate in the same-formula groups of the top-25 (`_ice_fuse.ice_candidates(_top25, _fms, top_n=25)`) — the same input `rerank_multi` fuses over, so both shipped top-2 carry scores whenever the fusion could have touched them.
- The shipped order: `_order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms, [_ice_m, _gl_m], [0.5, 0.5], top_n=25)`; rank1/rank2 = `_reordered[0]/[1]`, their GL scores `_gl_m.get(_reordered[0/1])`.
- Engine-1 preference: the position in `_top25` (pre-fusion list; `_base_scores = 1/(i+1)` is exactly that rank prior) — swap iff `_top25.index(_reordered[1]) < _top25.index(_reordered[0])`.
- Weak gate: `_weak_group()` (cells 41–42) — `frozen_candidate_evidence.parquet` `library_max < 0.825`, positive-only from `test.parquet`, extlib left rank 1.
- The swap itself is a pure-CPU post-pass inside cell 40's rerank loop (if both top-2 scored, margin + engine-1 check, then swap `_reordered[0]`/`[1]`): **no new `run_gl` call, ~0 extra GPU time**. Only if one insisted on scoring top-2 candidates that `ice_candidates` excluded would a 2-spectra-per-molecule `run_gl` be needed: ~540 spectra for the ~270 weak board molecules ≈ 1–2 min on the T4 (board throughput ≈ 10k candidate scores per 1,500 s budget ≈ 7/s; local CPU reference: 18.9k scores in 15,953 s ≈ 1.2/s per core) — noise against the stage's 2×1,500 s budget.

**GPU time if run as documented: 0 extra (scores reused); ≤ ~2 T4-minutes in the forced-coverage variant.** The bench says what it would buy: −0.025 dMRR on clean molecules, worst precisely in the weak group.

## Verdict

Drop idea 1's GLACIER swap. The leak hypothesis is confirmed with margin to spare; the rule loses on unseen molecules with both GLACIER variants, at every margin, and most of all in the weak group the board already shields. The compute is better spent on antigravity.md's idea 2/3 candidates (closed-loop de novo behind the weak gate, or the DreaMS↔GNN retriever), which do not depend on GLACIER recognizing molecules it was never shown.

Repro: `analysis/deepseek/an_swap_main.py` (protocol + results), `analysis/deepseek/an_swap_weak0.py` (weak/strong margin-0 split + GL-margin buckets), results in `analysis/deepseek/work/an_swap_main.json`. No Kaggle pushes, no submits.
