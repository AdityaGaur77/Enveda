NO-GO

# T15_MID — what orders the truth at ranks 2–10 on r5 clean

Base for every price: `kaggle/p531wcap` (0.543), r5 clean, 116 lists (`research/r1213/ft/hold_keys.txt`,
`n1_leakfree.load_lists`), md5 halves 56/60, units = summed MRR@25. Every price below is computed through the shipped
`gl_fuse.rerank_multi` call itself; the fast path used only inside the 2000-draw loops is verified identical to it on
116 lists × 9 weights × 3 bases, 0 mismatches (`work/t15m_parity.json`). Controls: a 2000-draw same-shape permutation
null, a 2000-draw random-channel placebo, and a 1000-draw score-jitter control (seed 1315). Verdict after the price: NO-GO.

## Defaults rejected

1. **Re-balance the four-paradigm vector (first thing everyone tries: shrink v10, raise cp).** Rejected: the shrink family
   is dead on this bench. `bal0.00` +0.0938, `bal0.05` +0.0495, `bal0.10` −0.0085, `bal0.15` −0.1406, `bal0.20` −0.2153,
   `bal0.24` −0.2392; single-channel `v10` −0.7438, `v9` −0.7106, `v11` −0.2141, `cp` +0.315 (4-dict spelling; the
   single-dict spelling priced below is +0.148 at w=1.0 — the gap is the `tie_eps` list, flagged under Idea 1). Only the cp
   corner survives; "make the vector more balanced" loses at every step.
2. **Sort the 2..10 (or 2..25) slice by the best single channel, with no prior anchor.** Rejected: `nnpop` +0.3877 with
   halves +0.7532 / −0.3655 (2..10) and −0.2652 (+0.4280 / −0.6932) over 2..25; `nnonly` −0.0317. The sign is carried by the
   half, so it is window-fitting, not a rule. Cell 37's own `1/(i+2)` anchor is the only variant that stays positive on both
   halves (priced below); the unanchored version was dropped for that reason.
3. **Re-open the rank-1/2 neural swap family (t12_tie).** Rejected before pricing: BRIEF_1212 line 3 — every tweak of that
   rule ties at 0.539–0.543; and rank 1 is 31/116 of the r5 lists but 0 of the 22 mid lists, so it cannot move this task.
   Listed only to say it was not re-proposed.

Also rejected by measurement, so nobody spends a probe: gating the re-sort on group size ≤ 2/3/4/5/6 fires 0/0/1/1/1 lists and
gives 0.00 units (`t15m_mech.json`); a threshold on the fused margin (`eps=0.5` / `1.0`) fires 27 / 9 lists for −0.0351 / 0.00.

**Antialgorithm check on the one rule kept (cp-only at cell 37 line 815).** (i) *Could it fit another project?* No — it is
welded to this notebook's `1/(i+2)` rank prior and to cell 37's same-formula grouping; the same idea elsewhere has no anchor
and no groups. (ii) *Is it what most would try first?* No — the natural first move is re-weighting the four paradigms, which
is item 1 above and loses at every step; nobody starts by rewriting one `else` branch. (iii) *Why does it fit HERE?* Because
on this bench ranks 2–10 are one formula family on 19/22 lists, and inside that family cp is the only channel above 0.66
AUC while the shipped 0.48-weight v10 is the worst at 0.446 — so replacing the vector at that one site is the only way the
bench can express the fact.

## Where the truth is (the fact that shaped the rule)

`nnpop` base, 116 lists, MRR 0.3266: absent 58, rank 1 on 31, **ranks 2–10 on 22** (2:7, 3:4, 4:2, 5:1, 6:1, 7:3, 8:1, 9:2,
10:1), ranks 11–25 on 5 (11, 15, 16, 23, 24). On **19 of the 22** mid lists all ten top-10 slots are one formula family, and
on **17 of 22** that family fills all 25 slots — ranks 2–10 is isomer ordering inside one family, not cross-formula ranking.
The only channels that see isomers are the per-isomer neural scores. Their within-ranks-2–10 pairwise AUC (truth vs the other
eight slots, z over the list, mean over the 22 lists) is **cp 0.667, v11 0.661, fused 4P 0.512, v9 0.476, v10 0.446**. The
shipped vector puts 0.48 on v10, the anti-signal in this slice — which is why the shipped re-sort *hurts* the fallback:
−0.3164 (fires 107, fix 1, hurt 12). This task's ceiling (rank 1 stays locked) is perfect ordering of the 22 mid lists to rank 2 =
**+4.42 units = +0.0381 MRR**; the +15.42 you get by also moving them to rank 1 is not available.

## Idea 1 — priced, rejected: make the neg fallback cp-only

`kaggle/p531wcap`, **cell 37** (absolute index in `cells`; code-cell #35 of 40), the zlib+base64 FC blob
(`# Cell 36: e160_0524_strat_k1_6p_h1n1 …`), decoded source **line 815**, the `else` branch (`_audit['n_neg_fused']`) taken
when neither ICE nor GL scored the molecule. Patch = decode the blob, replace this one line, re-encode.

old text (line 815, 16 leading spaces):
```
_sdicts, _lams = [_v10d, _v9d, _cd, _v11d], [0.48, 0.22, 0.16, 0.14]; _audit['n_neg_fused'] += 1
```
new text:
```
_sdicts, _lams = [_cd], [0.25]; _audit['n_neg_fused'] += 1
```
(single dict ⇒ the single-dict spelling priced below; the 4-dict `[0,0,1,0]` spelling differs on one list,
`CHDGJSXGBVKFIF`, by −0.1667, because ≥2 dicts switches on the `tie_eps` rounding.)

w is the smallest grid value positive on all four production-like half-sums (0.16 is already negative on `nnonly` half 0,
−0.0104; it also happens to be the smallest positive on all six); every larger w is a tune-to-the-max, and the total-max
w=3.0 is the classic half-fit (fit +0.6464, test −0.3927).

Price, r5 clean, 116 lists (halves fit/test):

| arm (single dict) | nnpop (0.3266) | nnpop h0 / h1 | nnpop fix/hurt | nnonly (0.2667) | san (0.0688) |
|---|---|---|---|---|---|
| shipped 4P `[.48,.22,.16,.14]` | **−0.3164** | −0.2118 / −0.1046 | 1 / 12 | −0.0369 (0/3) | **+3.2793** (20/2) |
| identity (no re-sort = queued `wsk`) | 0.0 | 0 / 0 | 0 / 0 | 0.0 | 0.0 |
| cp-only w=0.16 | +0.0967 | +0.0508 / +0.0459 | 5 / 0 | +0.0563 (6/2) | +0.4127 (14/0) |
| **cp-only w=0.25 (the patch)** | **+0.1776** | **+0.0946 / +0.0830** | **7 / 0** | **+0.1215 (7/1)** | **+0.6228 (16/0)** |
| cp-only w=0.5 | +0.2184 | +0.1276 / +0.0909 | 8 / 4 | +0.4514 (8/1) | +1.5802 (21/1) |
| cp-only w=0.75 | +0.3093 | +0.2526 / +0.0567 | 10 / 3 | +0.6455 (11/3) | +1.9980 (21/1) |
| cp-only w=1.0 | +0.1484 | +0.2514 / −0.1030 | 11 / 5 | +0.5605 (10/5) | +2.7738 (21/2) |

Relative to the shipped line on the same base the swap is +0.494 units at w=0.25 (+0.535 at w=0.5). At w=1.0 the movers are
HKASDKLLEVWKJA +0.0889 (t=9) and BPPDUZFXSHMETQ +0.0833 (t=4) up, CHDGJSXGBVKFIF −0.1667 (t=2, a 3-member group) and
ASRLBLHATMXGPC −0.0833 (t=3) down; at the patch weight the counts are 7/0 on nnpop and 7/1 on nnonly, i.e. the small dose
avoids every loss on the primary base.

Controls (seed 1315), at the patch weight unless stated:

| control | nnpop | nnonly | verdict |
|---|---|---|---|
| same-shape permutation in the moved groups, 2000 draws | mean −2.7997, p95 −1.8465, p 0.0005 (fires 105) | mean −3.4489, p95 −2.4438, p 0.0005 (fires 106) | arm is not a shuffle artefact |
| random channel placebo, 2000 draws | mean −0.0572, p95 +0.1107 (arm +0.1776, p 0.012) | mean −0.0501, p95 +0.1199 (arm +0.1215, p 0.049) | passes, thin on nnonly |
| cp jitter σ=0.25, 1000 draws | mean +0.1405, arm p 0.13 | mean **+0.1336**, arm p **0.65** | **fails** |
| cp jitter σ=0.5, 1000 draws | mean +0.1199, arm p 0.13 | mean +0.1352, arm p 0.60 | **fails** |
| jitter, w picked on half 0, half 1 kept | fit-half-1 mean −0.1655 (arm +0.0830, p 0.11) | fit-half-1 mean +0.357 (arm +0.0806, p **0.996**) | **fails** |

At w=0.5 the same controls read placebo p 0.032 / 0.001 and jitter p 0.55 / 0.062 — the placebo pass gets wider and the
jitter failure stays. At the patch weight the arm sits *inside* the jitter 95 % band on both bases (+0.178 vs p95 +0.192 on
`nnpop`, +0.122 vs +0.188 on `nnonly`), and on `nnonly` the fit-selected jitter even wins half 1 (+0.357 vs the arm's
+0.081). So the arm beats *noise* but not *blurred cp*: the units are the free MRR-convexity gain the brief warns about,
not a rule. That is the mandatory-control failure that decides the call. (`nnpop`'s fit-selected control overfits w=2.0 on
half 0 and loses half 1, which is why its p is 0.11 rather than 0.996; the fixed-σ rows still fail.)

Risk (ordered by weight):

1. **Reach.** The only audit on record (0.524-repro commit run, 400 molecules) has `n_pos_fused=11`, `n_neg_fused=1` on the 12
   processed lists; t14_wild.md bounds lists that lose the fusion at 33–100 of 400 (**8.3 % – 25 %**). The price assumes every
   list takes the fallback, so the board effect is +0.494 × 0.083–0.25 ≈ **+0.04–0.12 units ≈ +0.0004–0.0011 MRR**, and the
   marginal value over the queued `wsk` (same line, 0.0) is +0.18 × reach ≈ **+0.0001–0.0004 MRR**. It cannot flip anything.
2. **The base the patch sees is not the base that was priced.** On `nnpop`/`nnonly` the base order **is** the pool-level
   `0.48 / 0.22 / 0.16 / 0.14` fusion (`LAM` in `n1_leakfree.py`, identical to the vector at line 815), so those prices ask
   what one channel adds to a list that vector already ranked — not what the vector does to the FC order it actually faces.
   The only base without neural scores is `san` (independent sanpier order, MRR 0.0688), and there the shipped 4-vector
   **wins at every dose up to w=1.0**: +3.2793 vs +0.6228 at w=0.25 and +2.7738 at w=1.0 (4P beats cp on 12 lists, cp wins
   5). cp-only overtakes on `san` only at w≥1.25 — exactly the dose region where the `nnpop` arm is already half-negative
   (w=1.0 half 1 −0.1030, and negative at every larger w). So at the shippable dose the production-relevant direction of the
   swap is negative.
3. **One list sets the loss floor.** `CHDGJSXGBVKFIF` (3-member group) is the only list where the tie guard changes
   behaviour; any future arm must be priced in the single-dict spelling it ships in, and that list is a fixed −0.17.
4. `san` is a broken base (86/116 absent, rank 1 on 2 lists), so *no* stand-in matches the FC+AN2+6P production order: the r5
   price is conditional in both directions, which is why even a passing control would only justify a GPU probe.

## Why NO-GO, and what would change it

- The mechanism is real and correctly located: ranks 2–10 are one formula family on 19/22 lists, and cp is the only channel
  above 0.66 AUC inside it, while the shipped 0.48-weight v10 is the worst channel there (0.446).
- But the only *priceable* site inside cell 37 is the ICE/GL-missing fallback, which reaches 8–25 % of lists. Even a real
  +0.49-unit swap there collapses to ≤ +0.0011 MRR, and the queued `wsk` already banks the 4-vector's −0.3164 on that site.
- On the one base without neural scores the 4-vector beats cp-only, and the cp arm does not beat its own jitter control on
  either production-like base. Keep `wsk` queued; do not ship the cp swap.
- What would change the answer: (a) per-list ICE/GL scores on r5, which would let the *positive* branches (lines 809/811/813,
  ~92 % of fused lists) be priced for the same cp shift — that is where the leverage is; (b) a hidden-set audit showing the
  fallback is a large share of lists. Neither exists now.

Reproduction: `analysis/deepseek/work/t15m_cache.py` (one bench load), `t15m_grid.py` (slice AUC, shrink curve),
`t15m_parity.py` (fast path vs real `rerank_multi` on 9 weights × 3 bases, and the GL-computed grid), `t15m_final.py`
(parity, weight grid, shipped reference), `t15m_det.py` (histograms, 4P-vs-cp ledger, window sweep),
`t15m_fixhurt.py` (fix/hurt per weight), `t15m_null3.py` (placebo/jitter, 9 weights × 3 bases, 2000/1000 draws),
`t15m_perm25.py` (same-shape permutation at the patch weight), results in `work/t15m_*.json`, patch addressing in
`work/t15m_addr.py`, decoded cell in `work/t15m_cell37_decoded.py`. That scratch dir was cleaned between sessions, so
those files are no longer present; the second pass below re-derived its numbers from the two inputs that still exist
(`n1_leakfree.load_lists`, `gl_fuse.rerank_multi`).

## Second pass (Dec 14) — independent re-price, and a correction to Risk 2

A separate script path re-derived the ledger from scratch, same loader and the real `gl_fuse.rerank_multi` call. It
reproduced, to the digit: 22 mid lists, 6.5758 units, ceiling +4.42; the shipped 4P −0.3164 (107 fires, 1 fix, 12 hurt,
halves −0.2118 / −0.1046); the shrink curve (β 0.25 → −0.0835, 0.5 → −0.2006, 1.0 → −0.3164); the `eps=0.5` margin gate
(27 fires, −0.0351); the cp 0.667 / v11 0.661 / v10 0.446 slice AUCs. The 4-dict `[0,0,1,0]` spelling priced +0.3150 (11/4, halves +0.2514 / +0.0637); minus the −0.1667
`tie_eps` list (`CHDGJSXGBVKFIF`) that is the w=1.0 single-dict row, +0.1484.

**Correction to Risk 2.** `san` is not the best no-neural stand-in on r5. A pool-prior-only base (pop-frequency z, no
neural term; MRR 0.2289, same 116 lists) is closer to the FC order cell 37 actually re-sorts, and there the direction
reverses:

| pop-prior base (no neural score) | units | h0 / h1 | fix/hurt |
|---|---|---|---|
| shipped 4P `[.48,.22,.16,.14]` | +2.4833 | +0.9057 / +1.5776 | 16 / 4 |
| cp-only `[0,0,1,0]` | +2.6081 | +0.9672 / +1.6409 | 17 / 4 |
| cp+v11 `[0,0,.5,.5]` | +2.4180 | +0.9354 / +1.4826 | 15 / 3 |
| cp·2+v11 `[0,0,.667,.333]` | +2.6669 | +1.0010 / +1.6659 | 17 / 3 |

So on the base the notebook actually re-sorts, the shipped vector is **not** the loser Risk 2 claims: cp-only edges it by
+0.125 units (+0.0011 MRR at 100 % reach), and the four neural variants span only 0.25 units. The site itself is worth
≈ +2.5 units whichever variant is used, and that site is already shipped — which is why no change here is worth a probe.
What is genuinely base-dependent is the *sign* of the shipped re-sort: −0.32 where the base already contains the same
0.48/0.22/0.16/0.14 fusion (`nnpop`), +2.48 where it does not. The verdict is unchanged, and the cp patch's +0.125 is
inside the variant spread and still loses to its own cp-jitter control (σ=0.25 mean +0.303, p95 +0.53 vs the arm's
+0.315; σ=0.5 mean +0.306, p95 +0.68 — 200 draws, seed 1315).

One flag for whoever ships the queued `wsk`: its +0.3164 is the same base-conditional number with the sign flipped. If
the live order entering line 820 is prior-only (FC), skipping the fusion is not free. That price belongs to
`t14_wild.md`, not here, but it should be re-checked on an FC-order base before `wsk` ships.

Not re-derived in this pass: the single-dict `w=0.16/0.25/0.5/0.75` rows, the `san` rows and the placebo draws — they
were computed before the scratch dir was cleaned. The verdict does not depend on them: the jitter failure, the reach
bound and the 4P-vs-cp ledger above are all independent of those rows.
