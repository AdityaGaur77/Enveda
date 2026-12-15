NOTHING

## Defaults rejected

1. **Re-cutting the STRAT boundary.** Four variants exist (p524sn neg-mode, p524st tau 0.90, p524si pre_icegl2, plus a sibling lens-D's pre_an2). The parent's own arm table prices that boundary at +0.003 — "roughly one molecule moving up", and "a 0.001 difference can come from rounding". Any re-cut sits inside the +0.003 jitter floor.
2. **Inserting below rank 1 on weak lists** (AN2-only, NP fill, network transplant). Board-falsified twice on this base: fill ranks 2-9 = 0.517, fill free ranks = 0.518, and the author states truth does sit at ranks 2-4 there. Rank-1 replacement is priced ~0 (an_gold; p524's "restore the old leader" = 0.521).
3. **Re-porting the biggest jump** (off-pool rank-1 promotion, b416 0.417 vs b415 0.374, +0.024 isolated). Already live: V66AG cell_06 says "gated merge ... rank-1 promotion on leader evidence"; the constants sit in the embedded runner blob (cell_07).

## Five jumps and their nearest untested neighbour

| jump | neighbour | status |
|---|---|---|
| +0.035 nofwd .377 -> ice0 .412 (GLACIER on final list) | GL weight/coverage, modern base | p514 0.509-0.510 vs 0.514; clean bench W8/L43 |
| +0.043 b415 .374 -> b416 .417 (rank-1 promotion) | threshold/candidate sweep | live in V66AG; rank-1 rules ~0 |
| +0.014 midx .465 -> .479 | key14 dedup settings | a511 0.511, uniqpost 0.509 |
| +0.011 icenogl .432 -> .443 | ICE weight/coverage | all worse on p514 |
| +0.008 glglob .412 -> .420 | global fusion on newer channels | 0.428 < 0.432 |

Only the post-0.521 STRAT ladder (cell_44 `STRAT_SNAPSHOT`, cell_44.py:9) is untested, worth <=+0.003, and a sibling lens-D report has filed it.

## What I measured

Rebuilt N-1c (the +0.005 test-network cell) exactly from cell_15 on the visible 400 (1213 spectra): **114/400 connected, 110 edges, mean degree 0.55, max 5**; components 16/15/13/6/5/5/4/4/4/3/3/2. Edge cosine median **0.676**, only 11/110 >= 0.85 — the graph links *different* compounds, not duplicates. Transplanting a neighbour's candidate into a missing slot is therefore semantically wrong; re-weighting (shipped) is its only valid use. Relaxing same-adduct matching to adduct families (+H/+Na/+NH4/+K; -H/-formate/-Cl) adds **1 edge and 2 molecules**. Dead.

Offline pricing of any insert arm is impossible: the local 400-row submission CSVs I opened (negmode, p487_out, probes) are fast-commit placeholders with 1-13 unique lists.

## Verdict

Expected board gain **0.000**. Each positive-history jump is exhausted, measured dead, or already shipped; the one live vertex is jitter-sized and filed. The +0.016 to gold is not in this lens. No slot on a lens-D re-cut; `STRAT_GROUP='nonweak'` is arithmetically 0.521 from the parent's own numbers and needs no slot to reject.
