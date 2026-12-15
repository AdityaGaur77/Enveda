# AN_POPISO — real on the judge, reversed on the clean bench: NO-GO

## Defaults rejected

1. **Sweep k on all 234** — the `an_gate` reflex; 34 arms there, zero positive on frozen halves. Instead: one rule, one parameter, md5-fit-half frozen.
2. **Fit on the 75 misses** — selected on "popularity was overruled"; the control is the rank-1-right molecules, where firing costs MRR.
3. **Fit k on bench_npc** — spends the clean holdout on a builder-shaped popularity axis; the judge fit half sets k, the bench only receives it.

Checks: the control is `an_iso75`'s own mirror on this judge; md5 halves and move-to-top are existing repo/board mechanics.

## 1. Base rate — not a base rate on the judge

Truth at rank 1: 93 mids; with a same-formula rival at ranks 2-5 and both pop values present: 70. Rank 1 is more popular than its best same-formula rival in **64/70 = 91 %**. Miss-side mirror reproduces `an_iso75`: **50/61 = 82 %**. If popularity merely tracked rank, the miss-side rate would sit near 20 %. Both rates high: popularity points at the truth. Step 2 runs.

## 2. The preregistered rule — large on the judge

Promote the max-pop same-formula candidate at ranks 2-5 over rank 1 when pop ≥ k·pop(rank 1); move-to-top. k frozen at **1.0** (fit: 114 fires, precision 0.92, dMRR +0.229). Test half: **62 fires, W 51 / L 5, dMRR +0.2147 [+0.1608, +0.2692]**. No sub_rank ties exist in the shipped 25 (tie-averaging vacuous). Fires: 61 at rank 2, 37 at 3, 16 at 4-5. Subsumes the `an_gold` engine-1 rule (59 of 75 fires shared; stacking adds nothing).

## 3. The clean bench reverses it; p524 already consumes popularity

Bench fused = z(sc)+z(gl ftA)+z(pop) (reproduces HANDOFF 0.663; measured 0.6624). Its z(pop) term alone is worth **+0.174 MRR** (0.4882 without it) — the fusion's largest term; pop-only 0.433. The same rule at k=1.0 there: **test dMRR −0.0779 [−0.1002, −0.0554], W 8 / L 80, precision 0.12**. Bench base rates invert (hit 68 %, miss 22 %): once popularity has voted in the fused score, "more popular" tracks the fused choice, not the truth. (Rivals are popularity-selected by construction — ~14 most-popular + ~14 look-alikes per molecule — a bias against the rule; no board forecast either way.)

p524: popularity enters via DocPrior (POP_W = 0.12·pop/20 on ranks 2-25, rank 1 pinned), the formula-consensus overlay (docs blend, weight 1.10 of 2.35, scale 1.35 vs −log1p(rank), able to take rank 1 from positions 2-4), and upstream pop weights (0.15/0.25). The final ICE+GL rerank_multi and the judge's final fusion (FINAL_POP_LAM = 0, rank_rows.pop null) have no popularity term — why the judge residual exists.

## Verdict

**NO-GO for a board patch.** The +0.215 is the value of adding a popularity term to a final fusion that has none. The board's top pair is popularity-free but its rival pools are popularity-shaped; the only instrument pricing the rule where popularity is consumed gives −0.078. At the `an_gold` ~2 % transfer the judge number is ~+0.004; the board's own +0.003 came from undoing the docs-weighted overlay. The finding is "popularity is un-cashed at the top pair", not "popularity resolves isomers".

Scripts: `pop_base.py`, `pop_rule.py` (+ JSONs in `work/`).
