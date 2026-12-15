MAYBE — exactly one unswapped 4/4 place survives pricing (a deep rank-4+ challenger on nonweak ICE-covered lists); every other place the shipped kernel can have a close-call 4/4 pair but does not swap is an exact zero on the r5 bench, both orders.

# T16_NEWA — a NEW gate or list group with the close-call + 4/4 pattern

Wrote only under `analysis/deepseek/` and `work/t16_newa*`; `kaggle/` and `HANDOFF.md` untouched; nothing
pushed, submitted or downloaded. Bench = r5 clean 116 (`research/r1213/ft/hold_keys.txt` ∩
`work/r5_clean150.parquet`), md5 halves, the `c13_b_parity` harness (`n1_leakfree.load_lists` + `N.price`,
2,000-draw same-count jitter), both orders (`nnpop` = ship-like headline, `san` = second order as in
t16_slots). No cap, no arm-a/b slice, no V10-ratio guard, no lib guard, no fused-gate change is proposed;
`fused > 0` and the lib guard stay as shipped for every new fire.

## 1. The search: every place a 4/4 pair can exist without a swap today

I enumerated the shipped cell-41 gate line by line (leader unscored, neural-missing, `L[0] in _C2_BAD`,
rank-2 in `_C2_BAD`, rank-2 key None, same metric key at pick, lib guard, `fused > 0`, rank-2-only
challenger set, arm-a same-formula rule, the `sel` overlap drop) and measured each stratum on both orders
(`work/t16_newa_probe.py` → `t16_newa_probe.json`):

| stratum (4/4 agreement, no swap today) | nnpop | san | verdict |
|---|---:|---:|---|
| rank 2 is a stereo/tautomer of rank 1 (same metric key) | **0 lists** | **0** | dead twice: no reach, and the official metric strips stereo before tautomer canon (`ref_notebooks/metric_now`, HANDOFF 910) — a swap inside one metric identity is worth exactly 0.00 by construction |
| leader or rank 2 in `_C2_BAD` ('', C, CC, CCC) | 0 | 0 | dead |
| rank-2 metric key None | 0 | 0 | dead |
| ICE-blind rank-2 4/4, different formula (arm a skips it) | 0 | 0 | dead — the 1 (nnpop) / 4 (san) ICE-blind rank-2 4/4 lists are all same-formula, i.e. already arm-a fires |
| ICE-blind deep (rank ≥2) 4/4, different formula | 0 | 0 | dead (`t16_newa_refine.json`) |
| ICE-covered, rank 4+ 4/4 (rank 3 = wr3i, queued) | **1 list** | **38** | the only live family — priced in §3 |
| ranks 2↔3 swap on a 4/4 pair (control, never a rank-1 change) | 5 fires, **0.00 units**, p_ge 0.796 | 18 fires, **0.00**, p_ge 0.704 | dead: the truth is never at ranks 2-3 of those lists on either order |
| lists where ICE and GL disagree | — | — | not priceable: r5 has no ICE/GL member scores, so the c13_b_parity harness cannot see the group (excluded by the pricing rule, not by a zero) |

Fallback branch (cell 37, real `gl_fuse.rerank_multi`, neg_lams, as in t14_wild): the branch **cannot**
make rank-1 swaps — `_reord[0] == _top25[0]` is asserted (decoded L822), so "rank-1 swaps in the fallback
branch" do not exist structurally. Its rank-2 decisions never contradict a 4/4 either: the re-sort changed
rank 2 on 3 (nnpop) / 18 (san) lists and in **none** of them does the old rank-2 beat the new one on all
four member scores — a "don't demote a 4/4 rank-2" gate fires 0 times (`work/t16_newa_price.py`, arm J,
p_ge 1.0 degenerate). wsk (skip the branch outright) already ties 0.543.

## 2. The one live idea — cell 41: deep 4/4 fallback challenger, nonweak only

On ICE-covered lists where rank 2 is not a 4/4 challenger, the first candidate at rank **4 or deeper**
(rank 3 is left to wr3i, which is queued) that all four neural member scores rank above the leader, with
`fused > 0` and a different metric key, takes rank 1 — but only on **nonweak** lists. The nonweak
restriction is not a bench fit: it is the pipeline's own weak-group doctrine (cell 38: "in these lists the
answer is at rank 1 or missing"; the one bench-observed deep fire on a weak list demotes exactly such a
leader, −0.5 units, `VKUMKUZDZWHMQU`). Among deep candidates the highest-ranked wins; rank-2 candidates
always win over deep ones and sort ahead of them in the `sel` slices, so **no existing fire can be
displaced** — deep fires only fill leftover nonweak `[:30]` capacity on lists wcap never touches.

`kaggle/p531wcap`, cell 41, five exact edits (verified to compile and to reproduce wcap byte-identically
when they add nothing — `work/t16_newa_parity.py`):

1. after the `same = ...` line (L137) append:
```python
        if arm == 'b':
            same = same + [s for s in L[3:] if s not in _C2_BAD]  # t16newa: deep 4/4 fallback challengers, rank 4+ only (rank 3 = wr3i)
```
2. L174 `cands.sort(key=lambda t: (-t[0][0], -t[0][1], L.index(t[1])))` →
```python
        cands.sort(key=lambda t: (L.index(t[1]), -t[0][0], -t[0][1]) if arm == 'b' else (-t[0][0], -t[0][1], L.index(t[1])))
```
3. in the `out.append(dict(...))` (L181), after `n_agree=len(cands), lib=round(lib.get(mid, 0.0), 4),` insert
   `deep=int(arm == 'b' and L.index(c) > 1),`
4. L184 `out.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))` →
```python
    out.sort(key=lambda e: (e.get('deep', 0), -e['metric'], -e['second'], e['mid']))
```
5. L273 `sel = ...`, weak slice: `if x.get('weak') is True and x['mid'] not in sets[C2_ARM]` →
   `if x.get('weak') is True and not x.get('deep') and x['mid'] not in sets[C2_ARM]`

**Price** (r5 clean 116, patched shipping source exec'd, not a re-implementation):

| order | fires | fix/hurt/neutral | units | half0/half1 | jitter mean/p95 | p_ge |
|---|---:|---|---:|---|---|---|
| nnpop (ship-like) | **0** | 0/0/0 | 0.0000 | 0 / 0 | — (nothing to control) | — |
| san (second order) | 10 | **2/0**/8 | **+1.55** | +1.55 / 0.00 | +0.13 / +0.80 | **0.0005** |
| (context: unrestricted deep, weak incl.) | nnpop 2 / san 44 | −0.5 (both fires weak; one demotes a truth-at-rank-1 leader) / +4.24 (5/0, p_ge 0.0005) | | | | |

Parity: with the 5 edits, wcap's own fires are byte-identical (nnpop 4→4, san 33→33 kept, 0 lost, 0
changed) and the added set is exactly the measured 10 san fires (0 on nnpop). The two fixes:
`MLBROOJXUZKDHY` (truth 5 → 1, challenger at rank 5, fused +3.31) and `WUXSZVRSSSITPJ` (truth 4 → 1,
rank 4, fused +2.67) — strong-agreement cases, though their V10 raw ratios (18.6, 3.0) are not "close
calls"; deep fires are not rank-2 fires and I deliberately added no ratio condition (that family is
excluded and already running as wgi15/wgi3).

**Risk.** (a) On the ship-like order the bench shows nothing — 0 fires is no support, and the whole case
rests on the second order plus structural symmetry with the 3 public winners. (b) The failure mode is
real and observed on weak lists (truth at rank 1 demoted by a +2.2-fused 4/4 challenger); the nonweak
filter excludes both observed instances but n = 2. (c) Hidden reach is 0 (nnpop rate) to ~35 (san rate)
fires per 400, all inside unused nonweak cap capacity — if the caps bind, the idea adds nothing and costs
nothing. (d) On lists whose rank 2 shares the leader's metric key (0 on r5, unknown at 400), the pick now
falls through to a deep key-diff candidate — a small surface widening beyond the measured set, same rule.
(e) It stacks with wr3i (rank 3 untouched) and re-proposes nothing queued.

## 3. Verdict

MAYBE, spare-slot-only: take it only if a board slot frees up after the queued inverse-guard kernels; on
the ship-like order it is a guaranteed tie (0 fires), on the san-like order it is +2 fixes with the
jitter null at p_ge 0.0005, and it cannot displace an existing swap by construction. Everything else the
shipped kernel leaves unswapped is an exact zero on this bench — the close-call + 4/4 pattern has no
second home at ranks 1-3.

Files: `work/t16_newa_probe.py` → `t16_newa_probe.json` (stratum census, both orders),
`t16_newa_price.py` → `t16_newa_price.json` (fallback gate J, deep K, 2↔3 control H, real `rerank_multi`
+ real `_c2_neural`), `t16_newa_refine.py` → `t16_newa_refine.json` (nonweak K, arm-a form-diff),
`t16_newa_parity.py` → `t16_newa_parity.txt` (patched-source check), `t16_newa_peek.py`,
`t16_newa_verify.py` (sel-line cross-check vs `t16_slots.json`).
