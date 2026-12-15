NO-GO

T13_ORDER — keep the e160 fused margin as the arm-b cap order. On the only leak-free bench (r5 clean 116) no alternative order (agreed min margin, n_agree, lib score, rank-2 z) is ever better where the cap binds, two of the four cannot be priced at all, and at wcap's production caps (30/30) the order is a no-op on r5 because neither pool reaches 30. The one measurable fact cuts against every alternative: the single harmful weak fire (truth at rank 1) sits at fused position 16 of 17 — outside the cap that produced r2w's board flip — while agreed puts it 11th, rank-2 fused z 4th; switching orders would have fired it at cap 15 and cost −0.5 units.

Base for everything: kaggle/p531wcap (0.543). Its cell 41 runs `C2_ARM='a'`; arm-b lists enter only through the two sel slices `[x for x in fires['b'] if weak is False][:30] + [x for x in fires['b'] if weak is True][:30]`, each pre-ordered in `_c2_neural` by `out.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))` with metric = e160 fused margin, second = agreed margin. Arm a fires only on ICE-blind lists and arm b only on ICE-covered ones, so the sel-line `not in sets['a']` filter never removes an arm-b list: the two slices are independent queues and are priced separately.

## Defaults rejected

1. Scanning the orders on v69/web1208 or r8, where the eligible pools are big enough for caps to bind. Rejected: the V-model finals trained on v69/web1208 and 103/104 r8 molecules are in CV training (BRIEF leak rule); only the r5 clean 116 (`research/r1213/ft/hold_keys.txt` ∩ `work/r5_clean150.parquet`) is allowed, same as N1.
2. Fitting a learned combiner of {fused, agreed, z2, lib} on r5 and reporting its in-sample win. Rejected: the whole non-weak pool carries 4 fix events and the weak pool 0 — any fit is noise, and "learned ranker = popularity" is already a closed lesson (B_PARKED).
3. Substituting the pool `pop` column for the missing library score so the lib order could be priced. Rejected: pop is pool frequency, not library-match strength, and N1's pop sensitivity already showed a +0.25 pop term turns r2b's fires to zero — it would measure the proxy, not lib.

## 1. Setup

Harness `analysis/deepseek/work/t13_order.py` reuses N1's leak-free machinery unchanged (eligibility rule, deltas, jitter, md5 halves): 116 r5 clean lists, sanpier independent list order, neural-only fused-margin proxy (ICE/GL terms absent), positive-only weak proxy, [M+H]+ coverage proxy, library guard open. Jitter control 2,000 draws per (slice, cap), sampling the same number of rank-2 moves from the slice region (24 non-weak / 81 weak lists), shared across orders so order comparisons have no Monte-Carlo noise; md5 50/50 halves 56/60; seed 1213.

wcap arm-b eligibility, exactly the cell's rule: rank 2 has a different metric key than the leader (not C/CC/CCC), all 4 neural models score it above the leader, fused > 0. Pools: **non-weak 7, weak 17**. Both reproduce N1 exactly (r2b's 7 fires 4 fix/+2.0 units; r2w's 15 weak fires all neutral/0.0), which validates the harness.

Orders priced, all tiebroken like the cell (`-fused, -agreed, mid`):
- **fused** (status quo): `(-fused, -agreed, mid)`
- **agreed**: `(-agreed, -fused, mid)` — the agreed min margin as primary
- **nagree**: `(-votes, -fused, -agreed, mid)` — see §4: degenerate
- **z2fused**: `(-z2_fused, ...)` — rank-2 z under the same fusion, `sum lam_m Z_m[chal]`
- **z2san**: `(-z2_san, ...)` — rank-2 z under the independent sanpier scorer
- **lib**: unpriceable — see §4

## 2. At production caps the order is a no-op on r5

wcap caps both arm-b slices at 30. r5's pools are 7 and 17, so **every order fires the identical set and prices identically**:

| slice | k fired | units | fix/hurt | halves | jitter p95 |
|---|---:|---:|---:|---|---:|
| non-weak (any order) | 7/7 | +2.0 | 4/0 | +1.5/+0.5 | +1.5 |
| weak (any order) | 17/17 | −0.5 | 0/1 | +0.0/−0.5 | +0.0 |

The weak −0.5 is the cap change itself (17 > 15): r2w's cap-15 queue prices 0.0 and the 16th fire by fused order breaks a right leader. The board paid +1 flip for wcap; r5's weak population (17 eligible, one rank-1 truth) nets −0.5. Both are ~1-event effects — consistent with the t12_tie flip calibration, and it brackets the entire order question: on this bench, everything the order could change lives inside a ±0.5-unit window.

## 3. Where the cap binds, fused is never beaten

Every binding cap on r5 (weak k ≤ 16; non-weak k ≤ 6 — the latter never binds in production, public non-weak fires are ~1-7):

| cap | fused | agreed | nagree | z2fused | z2san | jitter p95 |
|---|---:|---:|---:|---:|---:|---:|
| weak 15 (r2w config) | **0.0** | −0.5 | **0.0** | −0.5 | −0.5 | 0.0 |
| weak 9 (ratio-matched to hidden cap 30, ~59 eligible) | **0.0** | **0.0** | **0.0** | −0.5 | **0.0** | 0.0 |
| weak 4 | **0.0** | **0.0** | **0.0** | −0.5 | **0.0** | 0.0 |
| non-weak 2 | +0.5 | +1.0 | +0.5 | +1.0 | 0.0 | +1.0 |
| non-weak 3 | +1.0 | +1.0 | +1.0 | +1.5 | +0.5 | +1.0 |
| non-weak 4 | **+1.5** | +1.0 | **+1.5** | **+1.5** | +1.0 | +1.0 |
| non-weak 6 | **+2.0** | +1.5 | **+2.0** | +1.5 | +1.5 | +1.5 |

- The alternative orders' only leads are +0.5 units (agreed/z2fused at non-weak k=2-3), inside the jitter p95 everywhere, and they reverse by k=4-6. Fit-half selection picks fused at every cap except non-weak k=2 (agreed), whose test half is 0.0. Nothing beats its control; nothing survives halves.
- The orders genuinely differ (Spearman vs fused: agreed 0.69-0.71, z2fused 0.51-0.79, z2san 0.21-0.39; 1-2 of 15 weak fires differ at cap 15), so this is not "all orders are the same order" — they pick different lists and still cannot win.
- The one event with a sign: weak-eligible `AIKCUENREJQMNO` has the truth at rank 1 (the same list N1's ISV audit broke). Its fused margin is the pool's second smallest (+0.48) → fused ranks it 16/17, out of the cap-15 queue. agreed ranks it 11th, z2fused 4th, z2san 12th — all three fire it at cap ≤ 15 and each pays −0.5 (z2fused pays from cap 4 on). n=1, so it is an anecdote, but it is the right direction of anecdote: the challenger-strength orders promote swaps against leaders the truth says are correct, exactly the failure the margin order happened to avoid. In production the weak cap is the only one that binds (hidden weak pool ≈ 17/81 × ~280 ≈ 59 eligible ≫ 30; non-weak ≈ 24 < 30), so keeping right-leader breakers out of the top-30 is precisely the order's one job there.

## 4. The two orders that cannot be priced

- **n_agree is degenerate in this base.** wcap's arm-b gate is strict 4/4 unanimity and the challenger is always list rank 2, so votes = 4 and `n_agree = len(cands) = 1` for every eligible list; the key falls through to fused exactly (Spearman 1.0, identical queue). It only discriminates inside a 3/4-vote pool — not in wcap, and that extension is already double-measured dead (r2d/r2x: 0 added units leak-free, 0 board flips).
- **lib is unpriceable on r5.** No `library_max` / `frozen_candidate_evidence.parquet` exists in any r5 pack (guard open in every r5 price, N1's known gap), and the pool files carry only `src` (99.9% pubchem) and pop. The board's one lib-axis probe, wlg (guard 0.825 → 0.90), produced exactly 0 public flips. There is no leak-free or board evidence that the lib direction carries signal; do not reorder by it blind.

## 5. Decision

No change to kaggle/p531wcap. The fused-margin order is the only one of the four alternatives' competitors that is (a) priced at all on the leak-free bench, (b) never worse than any alternative at any binding cap, and (c) better at the one binding configuration that produced a board win (weak cap 15: 0.0 vs −0.5 for agreed/z2fused/z2san). Switching the order would be unpriced risk on the hidden weak pool where cap 30 binds, to chase +0.5-unit jitter-level leads that reverse sign across caps and fail the halves test.

Idea 1 (documented rejection, not for a slot): arm-b agreed-first order — in cell 41 `_c2_neural`, change `cands.append(((agreed, fused) if arm == 'a' else (fused, agreed), c))` to `cands.append(((agreed, fused), c))` (arm a is already agreed-first; this flips arm b's metric/second). Price: weak cap 15 −0.5 units on r5 (fires `AIKCUENREJQMNO`, truth at rank 1), no gain at any other cap, no-op at caps 30/30 on r5. Risk: on the hidden pool (~59 weak eligible, cap 30) it re-ranks ~half the queue (Spearman 0.69) with no measurement anywhere that it keeps breakers out; it risks the weak-slice flip r2w/wcap already banked.

Idea 2: none. If the order is to be reconsidered, the missing measurement is a commit-mode rerun audit of wcap itself (`c2a_real_audit.json` from the hidden session, whose fired rows carry metric/second/lib per fire) — that is the only place the weak cap-30 queue and the lib column exist together. Until then the default stands.

## Files

- Harness: `analysis/deepseek/work/t13_order.py` → `work/t13_order.json` (pools, per-order queues, sweeps, jitter nulls, seed 1213, 2,000 draws).
- Cell-41 diffs of r2b/r2w/wcap/wa25: `work/_t13_diff.py` over `work/_t13_c41_*.py` (wcap = r2w with both sel slices 15 → 30; `C2_ARM='a'`).
- Reused leak-free machinery: `analysis/deepseek/n1_leakfree.py`, `n1_leakfree_san.py`; validation targets `work/n1_leakfree_san.json` (r2b 7 fires +2.0, r2w weak@15 0.0 — both reproduced exactly).
- Context: t12_tie.md (flip calibration, "gates bind not the caps" — the caps do bind, weak 17 > 15, but the r5 price of binding them is −0.5), A_FOR_MAIN.md (right-leader structure of misses).
