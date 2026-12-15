NO-GO

# T13_BLIND — is there a better order for the ICE-blind arm-a swap?

Short answer: no order has leverage to price. On the leak-free r5 bench the ICE-blind region is **11 lists, of which exactly one** has a gate-passing challenger at all under the ranking the board actually uses. A one-list region cannot distinguish an ordering; every alternative order I priced ties the shipped one to the digit, and the only variant with a positive number (`pop`-weighted, +0.833) needs a per-candidate popularity score that cell 41 does not have — i.e. it is not a one-cell change on `p531wcap`.

The one genuinely new fact is uncomfortable: **the gate's firing rate on blind lists is an artefact of the base ordering** (1/11 under the e160-fusion proxy, 9/11 under a subformula-ordered base, 0/11 under neural-only). That is not a signal, it is a warning that arm a's public behaviour is not reproducible from this bench.

Base for everything: `kaggle/p531wcap` (0.543). Cell 41 is byte-identical to `p531r2b` for arm a (`C2_ARM='a'`, `C2_CAP['a']=15`, `C2_LIB_GUARD=0.825`); only the arm-b `sel` slices differ (15→30 each). Arm a:

```python
159: agreed = min(z[c] - z[lead] for z in Zn)          # z over the final top 25
166: cands.append(((agreed, fused) if arm == 'a' else (fused, agreed), c))
174: cands.sort(key=lambda t: (-t[0][0], -t[0][1], L.index(t[1])))
184: out.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
```

so "the ordering" is three separate keys: which challenger per list (174, by `agreed`), and which lists (184, by `agreed` then `fused`).

---

## 1. The blind region, measured exactly

Cell 41's own comment defines arm a as *"ICE-blind lists (neither ICE nor GL scored any candidate: negative mode, unsimulable adduct, over budget)"*. I have cached ICEBERG/GLACIER output for these molecules (`work/brsig_ice_out.json`, `work/brsig_gl_out.json`), so the definition is checkable rather than proxied:

| fact | value |
|---|---|
| r5-clean lists | 116 |
| molecules with **zero** scored candidates in the cache | 12 / 150 |
| … of those, inside the clean 116 | **11** |
| clean lists with no `[M+H]+` adduct (n1's proxy) | **11** |
| the two sets | **identical** (same 11 keys) |

So `n1_leakfree`'s `[M+H]+` proxy is *exact* on the r5 clean set: every `[M+H]+`-absent list is one where neither ICEBERG nor GLACIER scored anything, and there is no blind list the proxy misses. That validates the bench's blind flag and closes the "define blindness better" question — there is nothing better available.

What does **not** work: defining blindness as "no scored candidate in the final top 25". The cache only ever scored the first 25 pool candidates of each molecule (median 25, some as few as 2), and only 21/116 lists have their e160-fusion top-25 inside that set, so that variant mostly detects *unsubmitted* candidates, not blindness. It inflates the region to 30 lists and is reported nowhere below.

## 2. Gate eligibility per base ordering (blind region only)

Same 11 lists, three ways of building the top 25 (`n1_leakfree.load_lists`):

| base ordering | blind lists | gate-passing lists | lists with ≥2 challengers | truth at rank 1 |
|---|---|---|---|---|
| `nnpop` — e160 fusion + 0.25·z(pop) (**production proxy**) | 11 | **1** | 0 | 1 |
| `san` — subformula-aware score | 11 | 9 | 8 | 0 |
| `nnonly` — fusion, no popularity term | 11 | **0** | 0 | 0 |

The gate is `same formula ∧ different InChIKey-14 ∧ all four raw scores above the leader`. On the fusion ordering, same-formula candidates essentially never survive into the top 25, so there is nothing to order. Under `san` they do — because that scorer puts same-formula analogues next to each other — which is exactly why `san` looks alive and the fusion does not.

## 3. The single decisive list

`IODMEDPPCXSFLD` is the only blind list the gate can reach under the fusion ordering, and it decides the whole arm:

| base | truth rank | gate candidates offered | shipped rule picks | price |
|---|---|---|---|---|
| `nnpop` | **1** | 1 (rank 2, agreed +0.120, fused +0.663, z(pop) −3.00) | that one → breaks the correct leader | **−0.500** |
| `san` | **6** | 5 (ranks 6, 8, 10, 13, 17) | rank 13 (max agreed +1.603) | −0.024 |
| `san`, `pop`-weighted key | 6 | 5 | rank 6 = the truth | **+0.833** |

Everything below follows from this table. The molecule's truth rank is 1 or 6 depending on which ordering you believe, and arm a fires on it under every variant. If truth is at rank 1, any arm-a swap on it loses 0.5 units; if at rank 6, only a popularity-aware key finds it. The bench cannot say which, and the board's per-list resolution is ±0.004.

## 4. Prices — r5 clean, 116 lists, md5 halves 56/60, 2000 rank-preserving jitter draws

Units are tie-averaged MRR@25 contributions vs a no-swap baseline on the same region; `jit p` = fraction of random list-moves with the actual challenger-rank mix that match or beat the arm.

| arm | nnpop: fires / units / halves / p | san: fires / units / halves / p |
|---|---|---|
| shipped `agreed` (pick + list) | 1 / **−0.500** / +0.000, −0.500 / 1.000 | 9 / **−0.024** / +0.000, −0.024 / 0.489 |
| `fused` first | 1 / −0.500 / +0.000, −0.500 / 1.000 | 9 / −0.024 / +0.000, −0.024 / 0.667 |
| `rank` (topmost challenger) | 1 / −0.500 / +0.000, −0.500 / 1.000 | 9 / −0.038 / −0.014, −0.024 / 1.000 |
| `min(cp,v11)` | 1 / −0.500 / +0.000, −0.500 / 1.000 | 9 / −0.024 / +0.000, −0.024 / 0.627 |
| `pop`-weighted (not implementable) | 1 / −0.500 / +0.000, −0.500 / 1.000 | 9 / **+0.833** / +0.000, +0.833 / 0.059 |
| oracle (gate the truth when offered) | 0 / 0.000 | 1 / +0.833 / +0.000, +0.833 / 0.098 |
| nothing fires | — / 0.000 | — / 0.000 |

Leverage check (does the order change anything at all?): under `nnpop` **every** variant produces the identical fire set — one list, one candidate, no tie for the list cap to break. Under `san` six of seven variants change the fire set, and the only change that matters is `IODMEDPPCXSFLD` 13→6. Zero variants win on both orderings; the best one (`pop`) wins on `san` by one list with a jitter p of 0.059, and cannot be written in cell 41.

The cap is a non-lever by construction: eligible = 1 < 15 on the credible ordering, and `wa25` (cap 15→25) tied 0.539 on the board. `agreed` ties (the only place `fused` could matter on the pick) occur on 0/116 lists, as `t12_weights.md` already found by sweeping 1,978 weight vectors.

## 5. Ideas (both weak; the honest recommendation is to spend neither slot)

**Idea 1 — margin floor for arm a.** Cell 41, line 162; one clause added:
```python
-            if not (_c2m.isfinite(agreed) and _c2m.isfinite(fused)):
+            if not (_c2m.isfinite(agreed) and _c2m.isfinite(fused)) or (arm == 'a' and agreed < 0.25):
```
Price: `nnpop` blind region 0 fires → **0.000** vs **−0.500** shipped (+0.500 on 11 lists = **+0.0043** per 116); halves +0.000 / +0.000. `san` blind region unchanged at −0.024 (8 fires, halves +0.000 / −0.024). Jitter p 1.000 on both — with ≤1 fire the control is degenerate, so this is a variance change, not an edge.
Risk: the 0.25 is read off one challenger (agreed +0.120), so it is post-hoc and has no power; it also deletes roughly half of arm a's board fires, and arm a's entire public history is +1 flip (0.527 → 0.531, `t12_tie.md`). If that lost flip sits on a blind list this change gives back the board's only arm-a gain.

**Idea 2 — make `fused` the primary arm-a key.** Cell 41, line 166:
```python
-            cands.append(((agreed, fused) if arm == 'a' else (fused, agreed), c))
+            cands.append(((fused, agreed), c))
```
This also re-sorts the list cap at line 184 (`metric` becomes the fused margin). Price: **exactly 0.000** on both orderings (nnpop −0.500 → −0.500; san −0.024 → −0.024; halves unchanged). Risk: none measurable — which is the problem. It is a pure-variance slot; the only reason to run it is if a slot is otherwise wasted and you want to prove the key is inert on the hidden set too.

## 6. Defaults rejected

Three things almost anyone would try first, and why they are not in this report:

1. **Re-fit the fusion weights.** Rejected by the code: arm a's pick is `min_k` over *unweighted* z-margins, so the weight vector has no path to the challenger; `fused` is only the second sort key, and exact `agreed` ties happen on 0/116 lists (`t12_weights.md`, 1,978 vectors, 0 pick changes). Not a project-forced choice — the code forces it.
2. **Move the caps.** Rejected by measurement: eligible = 1 < `C2_CAP['a']` = 15, and `wa25` (15→25) tied 0.539 on the board. A cap needs more eligible lists than exist.
3. **Define ICE-blindness from the cached ICE/GL scores on the final top 25.** Rejected by the coverage check in §1: the cache scored at most 25 pool candidates per molecule and only 21/116 lists have their top-25 inside that set, so that definition measures "unsubmitted", not "unscored". The molecule-level check ("neither ICE nor GL scored anything") is both the production definition and exactly equal to the `[M+H]+` proxy on these 116 lists.

Checks on what I did keep: it could not fit another project (arm a exists only because ICEBERG/GLACIER leave a hole, and the whole question is what to do inside that hole); it is not the first thing most would try (weights and caps are, both above); and it fits here in one sentence — the bench's blind region is 11 lists with one gate-eligible challenger, so the only question worth answering is whether *any* ordering has leverage, and the answer is no.

## 7. Caveats that bound this verdict

- **n = 1.** The verdict is "no measurable difference", not "the shipped order is optimal". With one eligible list the bench cannot rank orderings at all; a different hidden set could easily contain 5–10 and then the ordering matters. The r5 blind rate (11/116 ≈ 9.5%) applied to 400 hidden molecules gives ~38 blind molecules, of which — by this bench's gate rate under the fusion ordering (1/11) — ~3 have a gate-passing challenger. That is the real population, and it is where arm a's +1 public flip came from.
- **The gate's eligibility is order-sensitive** (1 vs 9 vs 0 across three plausible orderings). The bench's `nnpop` ordering is a proxy: it lacks `library_max`, the ICE/GL fusion terms and `STRAT`, so its top-25 is not the production top-25. This is the main reason I would not ship an ordering change on this evidence.
- **Bench vs board disagree at this sample size.** The bench prices arm a at −0.5 to −0.02 units on the blind region; the board prices arm a at +1 flip (0.527 → 0.531) and `wca` (arm-a cap 25) at 0.543, i.e. no better than wcap. Both are consistent with "arm a does almost nothing and the sign is coin-flip".

Work products: `analysis/deepseek/t13b_price.py` (pricing), `t13b_price.json`, `t13b_gates.py` (gate variants and the candidate tables in §3), `t13b_coverage.py`, `t13b_icecov.py` (blind-region validation).
