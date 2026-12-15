NO-GO

# T12_WEIGHTS — re-fitting the e160 fusion weights against `p531r2w`

**Verdict: no weight set can move `p531r2w`.** In this notebook the fusion vector is not a ranking
weight at all. Cell 41 ranks arm-a challengers by `agreed = min_k (z_k(c) − z_k(leader))`, which is
weight-free, and reads `fused = Σ lam_k (z_k(c) − z_k(leader))` only as the **second** sort key
(exact `agreed` ties). A sweep of 1,978 vectors — the whole 4-simplex at step .05, 2.5× rescalings,
and the degenerate vertices `(0,0,1,0)`, `(0,0,0,1)`, `(0,0,0,0)` — changes the picked challenger on
**0 of 116** r5 clean lists, and exact `agreed` ties occur on **0** of them. The other weight read,
`if arm == 'b' and not fused > 0`, is vacuous on arm-a lists: the candidate filter already requires
all four **raw** scores above the leader, so all four z-margins are positive and `fused > 0` holds for
every non-negative vector. The `_C2_LAMS_6` / `_C2_LAMS_5` sets are dead code (`C2_ARM = 'a'`).

Price bench: the 116 r5 clean lists (`research/r1213/ft/hold_keys.txt` ∩ `work/r5_clean150.parquet`),
md5 halves 56 fit / 60 test, no ICE/GL anywhere in r5 (so every list is arm-a/blind, exactly r2w's
arm). Leader and challenger identity come from two proxy orderings of the same lists — sanpier
(`san`) primary, 4-model + popularity (`nnpop`) as a sign check — because the production pre-swap
list is not in r5. Only the *comparison across weight vectors* is trustworthy here; the absolute net
is optimistic (the san proxy under-populates rank-1 truth, hence 0 breaks).

## Defaults rejected

1. **Grid-search the four weights, ship the fit winner.** `_C2_LAMS_A` is only the tie-break key in
   this cell, so the entire grid is a no-op — 1,978 vectors, 0 of 116 picks changed.
2. **Raise CP, the direction the r5 fusion bench likes** (+1.09 to +1.33 MRR-sum on the san proxy).
   CP enters `agreed` only through that min, which no weight touches; CP-dominant `(0.4,0.2,1.2,0)`,
   CP-only `(0,0,1,0)` and V11-only `(0,0,0,1)` are all inside the sweep and all change nothing.
3. **Cut or renormalise V11.** Same reason, plus the `fused > 0` gate it would supposedly affect is
   automatically true for every arm-a candidate — measured identical at 77/77 fires.
4. **Refit the six-model set.** `_C2_LAMS_6` / `_C2_LAMS_5` are unreachable while `C2_ARM = 'a'`;
   r5 also has no ICE/GL member scores, so the six-model vector could not be priced here anyway.

## What was measured

| weight lever | lam | fires | net (fix/break) | fit | test | control | verdict |
|---|---|---|---|---|---|---|---|
| shipped, agreed-first (r2w as-is) | .48/.22/.16/.14 | 77 | +11.0 (11/0) | +9.0 | +2.0 | — | reference |
| any lam, same rule | 1,978 vectors | 77 | **identical, 0 lists changed** | — | — | — | **inert** |
| `fused > 0` gate added, shipped lam | .48/.22/.16/.14 | 77 | +11.0 (11/0) | +9.0 | +2.0 | — | vacant |
| `fused > 0` gate, fit-selected lam | 0/0/0/1 | 77 | +11.0 | +9.0 | +2.0 | 2,000 random lam: p 1.00 | vacant |
| fused-first, shipped lam | .48/.22/.16/.14 | 77 | +11.0 (11/0) | +8.0 | +3.0 | — | not better |
| fused-first, fit-selected lam | 0/.20/.45/.35 | 77 | +13.0 | +10.0 | +3.0 | jitter p95 +3.0 → p .89; random-fit-selected p 1.00; margin-permutation null p .27 | fails |

Second proxy (`nnpop`): 4 of 116 lists even have a two-candidate pool, 9 fires, net −3.0 (0 fix,
3 break), test −2.0; every weight variant is again identical, and the fused-first fit winner is −2.0
on test (p 1.00). The sign flips between proxies, which is the whole story.

Cap sensitivity (san, accuracy units, `C2_CAP = 15` of ~400 molecules ≈ 4 of these 116 lists):
shipped +1 / +2 / +4 at caps 4 / 5 / 15; fused-first fit winner 0 / 0 / +3. So even the *losing*
variant is worth about one visible compound, the same order as r2w's entire +0.004.

## Ideas (both priced, neither ships)

**1. Let the weights rank: cell 41, make `fused` the primary key.**
One literal, one line: replace `cands.append(((agreed, fused) if arm == 'a' else (fused, agreed), c))`
with `cands.append(((fused, agreed), c))`.
*Price:* san proxy, cap 15: +3 vs the shipped +4; test half +3 vs +2 — inside the matched 2,000-draw
jitter (p95 +3.0 → p .89). Re-fitting the vector on the fit half picks `(0, .20, .45, .35)` and lands
on the same +3 test, with the procedure control at p 1.00 and the score-margin permutation null at
p .27. nnpop proxy: −2 on test. **No gain beyond jitter, either with the shipped or a refit vector.**
*Risk:* it deletes V10 (the strongest member) if you take the refit vector, flips sign on the second
proxy, and re-opens the rank-1 swap family the brief calls exhausted. Do not ship.

**2. Append arm b's gate to arm a: cell 41, line `if arm == 'b' and not fused > 0: continue`.**
Replace with `if not fused > 0: continue`.
*Price:* exactly 0.000 — 77/77 fires and +11.0 net on both proxies, and 0.000 for every lam (the
fit-selected vector is V11-only and still identical), because arm a's candidate filter guarantees all
four z-margins > 0. **Provably free and provably worthless.**
*Risk:* none today, but it is a trap for later: introduce any negative weight and this line silently
starts deleting fires with no price to show for it.

## Why this closes the lever

The board is a rank-1 hit rate (the notebook's own accounting is fixes/breaks at rank 1, cap 15 of
400). Every weight in this notebook — `_C2_LAMS_A`, the vacuous arm-b gate, the V2/V4 `w_mid`
consensus blend (ranks 2-25 only) — reorders or gates **ranks 2-25 while rank 1 is frozen by
`FUSE_KEEP1`**. For completeness the upstream e160 re-sort *does* respond to the weights (the
CP-dominant vector buys +1.09 MRR-sum on the san proxy, +1.33 with V11 removed), but that sort only
permutes ranks 2-25 inside same-formula groups, which a top-1 board cannot see; its entire headroom
is 4.74 MRR-sum over 116 lists of within-group movement.

Anything that could actually move 0.539 has to change rank 1 — i.e. the swap rule itself, not its
weights. Re-fitting the e160 fusion weights is a dead lever, not a weak one.

*Artifacts: `t12w_armA.py` (inertness sweep), `t12w_armA_price.py` (fused-first), `t12w_gate.py`
(gate vacuity), `t12w_lib.py` (loader/rerank emulation, verified against `gl_fuse.rerank_multi`,
81/81 lists); results in `work/t12w_armA.json`, `work/t12w_armA_price.json`, `work/t12w_gate.json`.
Price basis: r5 clean only, 116 lists, md5 halves 56/60; no push, no submit, nothing outside
`analysis/deepseek/` touched.*
