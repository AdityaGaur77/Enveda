NO-GO

# N3_IDEAS — new non-neural-vote single-change rules on p531r2b (overnight 12-11/12)

Verdict: **no rule qualifies.** 35 per-candidate features (32 fixed-chemistry/spectral + 3 neural controls
`nn`/`san`/`pop`) were priced on the leak-free r5 clean bench (116 lists) with a 20,000-draw jitter control, a
within-list feature-shuffle control and both md5 halves.
Everything either loses, sits below its shuffle control, or only looks positive when the near-tie gate width is
picked by looking at the full sample (fit-half selection then loses on the test half). The only arm that clears
the controls at a fixed setting is `pop` — the closed popularity prior. Details, exact patches and rejection
reasons below. Nothing was built, nothing was pushed, no notebook file was touched.

## Defaults rejected (3 checks each: fits any project? / what most try first? / why here?)

1. **Another neural voter** (use `san`/sanpier, V11-only, or 3-of-4 agreement). Most-tried and already closed:
   R\* / r2d / r2w / r2x / ISV / ns are all this family, and `san` here prices -0.0202 (19 fires, 1 rescue,
   6 breaks). It is also not a new information source at all — same e160 checkpoints, re-weighted.
2. **A popularity / size prior** (re-tune `lam`, or nudge `pop` inside the list). Closed twice (popularity prior,
   weak-group tail fill ranks 2-25). On this bench `pop` is in fact the best fixed arm of the whole night
   (+0.0227, 25 fires, 4 rescues, 0 breaks) — which is exactly why it must not come back: the bench is
   reproducing the closed prior, not discovering anything.
3. **A learned/stacked reranker over descriptors.** Closed ("learned ranker: lift = popularity"), needs
   training, and would not be cheap at inference. Rejected on cost and on being a re-run.

Also rejected before design: **injecting score jitter / temperature** — SKILL_RULE says tie-averaged MRR@25 is
convex, so noise alone gains ~+0.003; that is a metric artifact, not information, and it is now the control
rather than the idea.

## Power of the r5 clean bench — read this before any price below

* 116 leak-free lists, 56 with the truth inside the top 25. Per-list MRR sd 0.4196 -> **SE(mean MRR) = 0.039**.
* The one family that actually won the board, r2b's 4/4 neural near-tie swap, prices **+0.0000 on this bench**
  (4 fires, 1 rescue, 1 break). The bench is blind to the effect we are chasing, in the region that matters.
* Board +0.004 ~ bench +0.0154 (r2b: 3.0 units / 195 lists) = **0.4 SE here**. A rule would need roughly
  +0.04 bench MRR (>1 SE) before "it passed" means anything.
* 60/116 lists have the truth absent from the top 25; their contribution is exactly 0 for every rule, so all
  priced gains are computed over the full 116 (conservative denominator).

## What was priced

Ordering = a_lists proxy for the p531r2b list: 4-V-model z-sum (weights .48/.22/.16/.14) + 0.25 z(pop), top 25.
The action of every arm is a permutation of those 25 rows — the same thing cell 41 can do. Features are fixed
chemistry (RDKit descriptors, magma BDE fragment kit `enumerate_cleavage_v2` / `score_spectrum_magma_v2`,
structure flags); **no feature is a V-model score**, except `nn`/`san`/`pop` which are included only as controls.

| arm (r5 clean, 116) | fires | resc/brk | full gain | fit / test | control | verdict |
|---|---|---|---|---|---|---|
| rank-1 promotion, any rank 2-25: 35 feats x 2 signs x delta grid, fit-selected | 5-82 | 0-1 / 0-7 | **best -0.0012** (m_cal+1, 10 fires, 0 rescues) | no arm positive on both halves (4 have fit>0, all 4 have test<0) | jitter p95 -0.0002 | dead |
| same, repeated at lam 0, .15, .25, .40 | - | - | **negative at every lam** (hbd -0.021..-0.026, rot -0.020..-0.035, m_cal -0.002..-0.038) | - | - | dead |
| rank-1 promotion, ranks 2-5 only | 5-18 | 0-1 / 0-3 | best +0.0000 (m_nfrag+1) | 0 / 0 | jitter p95 +0.0014 | dead |
| full tail reorder (sort ranks 2-25 by feature) | 116 | - | best non-closed +0.0020 (spiro+1) | +0.0077 / -0.0032 | shuffle p95 +0.0026, jitter mean -0.0246 | fails |
| best-tail-to-rank-2 reorder | 116 | - | best non-closed +0.0021 (spiro+1) | +0.0062 / -0.0018 | shuffle p95 +0.0024 | fails |
| near-tie gate (rank1-rank2 gap < 0.2) + min-HBD to rank 1 | 23 | 5 / 1 | **+0.0216** | +0.0208 / +0.0224 | jitter p95 +0.0069 (p=0.0004); shuffle p95 +0.0114 | see Idea 1 |
| near-tie gate + max-pop to rank 1 | 25 | 4 / 0 | +0.0227 | +0.0056 / +0.0386 | closed prior | closed |
| near-tie gate, gate only (swap all 1<->2) | 32 | 3 / 1 | +0.0086 | - | no feature | baseline |
| magma fragment coverage (cal/bde/cov1/frac, + and -) | 10-82 | 0 / 0-6 | -0.0012 .. -0.0108 | mixed | jitter | dead |

The near-tie gate is worth naming: in the 32 lists whose rank-1/rank-2 gap is < 0.2 z, the leader is right in
only **1 of 12** truth-present lists. That gate alone is worth +0.0086 (3 rescues, 1 break) and needs no
feature at all — it is the bench's rank-2 excess in that region (the same bias r3_rule flagged: "truth at rank 2
more often than rank 1 here, so jitter is high"), not a discoverable rule.

## Idea 1 — REJECT (looks real at a hand-picked setting, fails fit/test)

**Exact change on p531r2b (cell 41, `_c2_neural`, one new arm).** Add arm `'d'`: for every list, let
`ch = argmin(RDKit NumHDonors(s) for s in L[1:25] if s not in _C2_BAD and formula(s)==formula(L[0]))`, and fire
`(lead, ch)` when `abs(fused) < C2_NEAR` (C2_NEAR = 0.2; bench proxy = the rank1-rank2 gap of that z-sum) and
`NumHDonors(ch) < NumHDonors(lead)`; then union it into `sel` at line 273 with its own cap 15, on non-weak lists
only (the `weak` flag is computed two lines above). It is one predicate plus one union entry; RDKit
`CalcNumHBD` on 25 rows is microseconds.

**Price.** eps=0.2, delta=0, cap over ranks 2-25: 23 fires, 5 rescues, 1 break, **+0.0216 MRR** (fit half
+0.0208, test half +0.0224). Gate-matched jitter (20,000 draws, random challenger in 2-25 inside the same
gated lists): mean -0.0028, p95 +0.0069, p(>=obs) = 0.0004. Within-list HBD shuffle (500 draws): p95 +0.0114,
so 1.9x above the shuffle line. Gate-only baseline +0.0086, so the feature itself adds +0.0130.

**Why it is still a NO-GO.** (a) **Fit-half gate selection kills it**: selecting eps on half A (md5%2==0) over
{0.05..0.5} picks eps=0.4, and the test half is then **-0.0250** (full +0.0029). The positive numbers require
choosing eps in 0.15-0.3 after seeing all 116 lists. (b) 3 of the 5 rescues are the *same three* rank-2 truths
that the gate alone finds; the feature itself adds two deep rescues and avoids the gate's one break — on n=12
truth-present gated lists. (c) `aro+1` catches the same 3/3 rank-2 truths, so "HBD" is not uniquely identified —
70 arms were scanned and this one is the maximum, which is the definition of a mined maximum at this sample size.
**Risk if built anyway:** fires on ~20% of lists inside the gate (~10-15% after the non-weak filter; r2b fires on
~11/60), i.e. 30-40 rank-1 moves; if the effect is bench bias the board move is -0.002..-0.004, the same order as
the co3/fl2 tail-fill loss.

## Idea 2 — REJECT (chemically motivated, unpriceable on r5)

**Exact change.** Neutral-loss-cued structural selection: if any spectrum has a peak within 10 ppm of
`precursor_mz - 162.0528` (or `-176.0321`) at >=5% of base intensity, the query is a glycoside/glucuronide, so
replace the 4/4 neural-agreement challenger with the best-ranked candidate containing a pyranose (6-ring, 5C+1O,
>=3 OH); same `(lead, chal)` swap.

**Price.** Only **1 of 116** clean lists shows a 162-loss peak and only 3 of 56 truth-present lists contain a
sugar at all. The rule fires once and is **wrong** on that list (JPYBMONFRHSCPI, truth at rank 10, promoted
index 2). Unpriceable: no jitter, no halves, no CI. Reach on the hidden set is of the same order (~1%), so even a
perfect rule cannot move the board.
**Risk:** none, and no upside either. This is the "reach ~1-2 fires" class already rejected for water-loss and
ISDB-LOTUS. If a future bench has glycoside-rich queries, this is the idea to revive; r5 clean does not.

## Idea 3 — REJECT (below its own shuffle control)

**Exact change.** After the arm a/b swap, re-sort ranks 2-25 by descending aromatic-ring count (or ascending
magma predicted-fragment count) so the tail is no longer in neural order; rank 1 untouched.

**Price.** +0.0005 (aro, full sort) / +0.0020 (spiro, full sort; fit +0.0077, test -0.0032). Shuffle controls:
p95 -0.0004 (aro) and +0.0026 (spiro); best-tail-to-rank-2 variant +0.0021 vs shuffle p95 +0.0024. Halves
disagree. MRR only moves at 1/k, so the ceiling is tiny and the sign is unstable.
**Risk:** ~0.002 either way; also collides with r2c, which already re-sorts ranks 2-25 with a real model.

## Recommendation

Build nothing from N3. The slot budget should stay on the built probes (r2d / r2w / r2x / ISV); an arm whose
honest fit/test read is -0.025 on the test half does not deserve a board submission three days before the
deadline. If one N3 probe is forced for coverage, Idea 1 with eps frozen at 0.2 (never refit), non-weak lists
only, cap 15, is the least-bad: expected 0 +/- 0.004, and it is at least disjoint from r2b's fire set on r5
(r2b: 4 fires, +0.0000 here).

## Artefacts (all under analysis/deepseek/)

`n3_harness.py` (loader + features + price/jitter/shuffle), `n3_screen.py` (35x2 rank-1 screen, lam sweep),
`n3_screen2.py` (tail reorder + ranks 2-5), `n3_screen3.py` (near-tie gate), `n3_controls.py` (20k gated jitter,
shuffle), `n3_swap12.py` (minimal 1<->2 form), `n3_fitselect.py` (the fit/test kill), `n3_power.py`,
`n3_final.py`, `n3_detail.py`, `n3_gated_detail.py`, `n3_probe_loss.py`, `n3_gatecheck.py`; caches/JSON in
`work/_n3_feats.pkl`, `work/n3_screen*.json`. Every number above is re-runnable from these.
