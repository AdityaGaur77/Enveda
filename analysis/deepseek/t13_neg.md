NO-GO

# T13_NEG — negative-mode-only lists on r5 clean

Bottom line: 11 of the 116 r5-clean lists are negative-mode-only (every spectrum is `[M-H]-`, no positive scan, so ICEBERG/GLACIER score nothing). Their MRR@25 is **0.042** on the subformula order and **0.303** on the neural+popularity order. The shipped arm-a swap fires on 9 of them and is a net **−0.024 / −0.500** units. The one cheap change that recovers a buried truth (relaxing the 4/4 vote gate to 3/4 **on these lists only**) is worth +0.726 units = +0.0063 per 116 = about **+1 board flip**, but it is *one list*, entirely inside one md5 half, its control p is 0.09–0.19, and the fit half is structurally empty. Ship neither it nor its inverse (deleting arm a on neg-only), which the board has already priced at −1 flip.

## Defaults rejected

1. **Relax the vote gate everywhere (4/4 → 3/4 or k-of-4).** Already spent: `r2d` adds exactly this 3/4 gate to the arm-b swap, priced at 0.00 added units on r5 and 0.535 on the board (`n1_leakfree.md`, `BRIEF_1212.md`), and `r2x` (all additions) also added nothing. A global loosening touches the other 105 lists to help these 11. The version priced here is different: gated to `mid ∈ neg_only`, so it cannot move a covered list.
2. **Move the arm-a cap (15 → 25/30, or a neg-only cap).** The cap cannot bind on this region: arm a's production universe is only the blind lists (`t13_blind.md` §1 checks the cached ICE/GL output: 12/150 molecules have no scored candidate, 11 of them inside the clean 116, the same 11), and 9–10 of those 11 are eligible — below `C2_CAP['a'] = 15`. Board agrees: `wa25` (cap 25) tied 0.539 and `c30` (cap 30) tied 0.531.
3. **Recover the neg-only truths from the library / analog channel.** Ruled out by the files: none of the 11 keys occurs in `data/train.parquet` (0/11), and the bench's query key *is* the answer key (`truth_skey == qk`), so any direct or mass-shift library match would already have put the truth at rank 1. The shipped analog generator returns candidates for 1/11 of these lists (`PSIRYXWQEOZQRA`, 6 candidates) and the truth is not among them. The library is not negative-blind either — 256k `[M-H]-` spectra of 1.22M — so this is a coverage hole, not a polarity bug.

## The region, measured

Definition: `set(qk) where every pol in r5_spectra.parquet is negative` → 11 keys, all adduct `[M-H]-`. This is the same 11-list set `t13_blind.md` validated as the ICE/GL-blind region, so the polarity proxy and the score-coverage definition coincide. On the real `data/test.parquet` the same definition gives 27/400 molecules (25 `[M-H]-`, 2 `[M+CH2O2-H]-`, 9 with a single spectrum), i.e. the region is 6.8 % of the hidden board, close to the bench's 9.5 %.

Truth position in the submitted top 25 (`0` = absent), and what the shipped arm a does:

| qk | md5 half | truth rank san / nnpop | arm-a fire rank (san) | ΔMRR@25 |
|---|---|---:|---:|---:|
| AWHDVZWHFDKKGF | fit | 0 / 0 | 5 | 0 |
| DFYNDZWKSXDOLJ | fit | 0 / 0 | — | 0 |
| GVQNVXICGHLXAI | test | 22 / 1 | 19 | 0 |
| IMYHPGUNXNZTII | test | 0 / 0 | 25 | 0 |
| IODMEDPPCXSFLD | test | 6 / 1 | 13 | **−0.0238** (6→7) |
| KQWFHQGMRAXFAJ | fit | 0 / 3 | 7 | 0 |
| NXGYEXKHKCVGSG | test | 0 / 0 | 14 | 0 |
| PGFQVSUSZHWQKV | test | 4 / 1 | — | 0 |
| PLRPWVSWENVYGK | test | 0 / 0 | 4 | 0 |
| PSIRYXWQEOZQRA | test | 0 / 0 | 19 | 0 |
| PXVJLADZHPMGEL | fit | 0 / 0 | 5 | 0 |

A swap moves only rank 1..r−1 down and leaves ranks > r alone, so it **fixes** a list only when the truth *is* the challenger, **hurts** only when the truth sits above it, and is neutral otherwise. That is why 8 of the 9 fires are neutral: seven are on lists whose truth is absent from the top 25, and one (`GVQNVXICGHLXAI`) has its truth below the promoted rank.

| variant | fires | fix/hurt | units (11 lists) | halves (fit/test) | jitter p95 | p | region MRR@25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| no swap (baseline) | 0 | 0/0 | 0.000 | 0.000 / 0.000 | — | — | 0.0420 san, 0.3030 nnpop |
| shipped arm a, 4/4 | 9 / 1 | 0/1 · 0/1 | −0.0238 · −0.5000 | 0/−0.0238 · 0/−0.5000 | +0.7262 · 0.0000 | 0.732 · 1.000 | 0.0398 san, 0.2576 nnpop |
| skip arm a on neg-only (= `p531pos`) | 0 | 0/0 | +0.0238 · +0.5000 | 0/+0.0238 · 0/+0.5000 | degenerate | 1.000 | 0.0420 san, 0.3030 nnpop |
| 3/4 gate on neg-only (Idea 1) | 10 / 1 | 1/1 · 0/1 | +0.7262 · −0.5000 | 0/+0.7262 · 0/−0.5000 | +0.7500 · 0.0000 | 0.190 · 1.000 | **0.1080 san**, 0.2576 nnpop |
| 3/4 + challenger rank ≤ 5 | 10 / 1 | 1/0 · 0/1 | +0.7500 · −0.5000 | 0/+0.7500 · 0/−0.5000 | +0.7500 · 0.0000 | 0.280 · 1.000 | 0.1102 san, 0.2576 nnpop |

Both orderings are the n1 proxies (`san` = subformula-aware, primary; `nnpop` = e160 fusion + 0.25·z(pop), the production proxy per `t13_blind.md`); where a cell has two numbers they are `san · nnpop`. Control = n1's rule: 2 000 draws of the same region, same fire count, same challenger-rank mix, no list twice. The fit/test split is `md5(qk) mod 2`, 4/7.

**The fit half is dead on the primary order.** All four fit-half lists have their truth absent from the top 25 under `san` (third column of the first table), so every permutation-based neg-only change has halves `0.000 / x` and can never pass a both-halves test. Under `nnpop` one fit-half list (`KQWFHQGMRAXFAJ`, truth 3) has a truth, but no variant's gate reaches it (2/4 votes, no candidate). Any neg-only-only change is therefore unpriceable under the brief's own split, by construction, not by bad luck.

## Idea 1 — 3/4 vote gate, neg-only lists only (cell 41)

The only change with a positive price. `PGFQVSUSZHWQKV` buries its truth at rank 4 behind a same-formula near-isomer (leader `C1=CC=C(C=C1)P(=O)(O)OF`, truth `C1=CC=C(C=C1)OP(=O)(O)F` — O and F swapped); three of the four scorers put the truth above the leader, one dissents, so the 4/4 gate never sees it. A 3-of-4 gate on neg-only lists promotes it 4→1: +0.75 units, and `PGFQ` is the *only* added fire on the whole bench.

`kaggle/p531wcap`, cell 41 — four edits:

```python
# 1. new helper, after _c2_libmax (same detector as p531pos, aligned to _weak_group's `po`)
def _c2_negonly(g):
    t = _c2pd.read_parquet(_c2o.path.join(str(g['COMP']), 'test.parquet'),
                           columns=['molecule_id', 'ionization_mode'])
    po = t.assign(p=t.ionization_mode.astype(str).str.strip().str.lower().str.startswith('pos')) \
          .groupby(t.molecule_id.astype(str)).p.all()
    return frozenset(po.index[~po])

# 2. cell line 111
-def _c2_neural(arm, final, S, lib, guard, formula, key, deadline):
+def _c2_neural(arm, final, S, lib, guard, formula, key, deadline, neg_only=frozenset()):

# 3. cell line 157 (the 4/4 gate)
-            if not all(_c2m.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
-                continue
+            if not all(_c2m.isfinite(x) for x in rc):
+                continue
+            need = 3 if (arm == 'a' and mid in neg_only) else 4
+            if sum(x > y for x, y in zip(rc, rl)) < need:
+                continue

# 4. cell line 243 and cell line 252
         formula, key = _c2_chem()
+        neg = _c2_negonly(g)
...
-                    e, s = _c2_neural(arm, final, S, lib, guard, formula, key, deadline)
+                    e, s = _c2_neural(arm, final, S, lib, guard, formula, key, deadline, neg)
```

Price: +0.7262 units on 11 lists = +0.0660 MRR on the region = +0.0063 per 116, +0.0045 at the hidden 6.8 % share ≈ **+1 flip**. Halves 0.000 / +0.7262. Control p 0.190 for the full arm, 0.089 for the added single fire (p95 = 0.75 = the observed value, so it ties the control, does not beat it).

Risk, three ways:

- **One event.** A single list decides the sign; the same 11 lists give −0.5 under the other proxy order. By the brief's control rule (+0.75 vs p95 +0.75) this is a variance move, not an edge.
- **The cap eats it on a real run.** Every 3/4 fire has `agreed = min_k(z(c)−z(lead)) ≤ 0` by definition (one scorer dissents), so it sorts strictly below every 4/4 fire in `out.sort(key=lambda e: (-e['metric'], …))` and `e[:C2_CAP]` cuts it first. Under the `san` order the same order makes arm a eligible on 9/11 of the region, so on 27 hidden neg-only lists ~22 pass for 15 slots and `PGFQ`'s class is the first thing dropped. Under `nnpop` it never fires at all. The change is only live if the hidden gate rate is low *and* the hidden order buries a truth at a near-isomer (the exact thing this bench cannot prove).
- **It admits every 3/4 same-formula near-isomer on neg-only lists**, and the region's history is a coin flip (below). It deletes no existing fire, so the downside is bounded by the cap slack, not by a measured rate.

## Idea 2 — delete arm a on neg-only lists (the `p531pos` change, ported to `p531wcap`)

This is the change the base has *already* been tested against, and it is the reason this region cannot be priced. Insert after cell line 259:

```python
            fires[arm], stats[arm] = (e if arm == 'b' else e[:C2_CAP]), dict(s, eligible=len(e), fired=min(len(e), C2_CAP))
+            if arm == 'a':
+                _neg = _c2_negonly(g)
+                fires['a'] = [x for x in fires['a'] if x['mid'] not in _neg]
+                stats['a'] = dict(stats['a'], neg_only_dropped=len(e) - len(fires['a']))
```

plus `_c2_negonly` from Idea 1 (helper only, no gate edit).

Price: r5 +0.0238 (san) / +0.500 (nnpop) — it removes the only non-neutral event in the region (the `IODMEDPPCXSFLD` descends from 1→2 under `nnpop`, 6→7 under `san`) and takes the region MRR to 0.0420 / 0.3030, i.e. the no-swap baseline. **The board measured the same change at −0.004** (`p531pos` 0.527 against its parent `p531s` 0.531). One flip, opposite sign.

Risk: it deletes the only public gain arm a has (+1 flip, 0.527→0.531), and the bench says that gain is a loss. The bench prices the deletion at +0.02 (san) / +0.5 (nnpop) units, the board at −0.004: both are within one flip of zero, so the measurement has no power either way, and shipping either sign is a coin toss on a 27-list region.

## What this settles

The `p531pos` comment ("bench: neural overrule nets −12..−14 there") is not reproducible on this bench: the largest negative I can price in the region is −0.5 units (one correct leader broken), and the whole region only holds 3–4 truths. Twelve units would require ~24 broken lists in an 11-list region. Meanwhile the board priced *keeping* arm a on neg-only at +1 flip. Both statements are chasing the same 1–2 lists.

The stable facts are: on `san` the truth is either absent (8 lists) or buried at rank 4–22 (3 lists), and on `nnpop` it is at rank 1 (3 lists), rank 3 (1) or absent (7); arm a's gate has **no fix available** at 4/4 under either order; and 8 of its 9 fires cannot move the score. A neg-only-only change is therefore decided by one list, its fit half holds no truth, and no variant can clear the halves + control gates. Keep `p531wcap` as it is for these lists.

## Files

- `t13_neg_define.py` — defines the 11 keys, truth ranks and baseline MRR in both orders.
- `t13_neg_price.py`, `work/t13_neg_price.json` — cell-faithful gate variants and region prices.
- `t13_neg_crosscheck.py` — proves the reimplemented gate reproduces `_c2_neural('a', …)` exactly (same 9 fires, same ranks).
- `t13_neg_final.py`, `work/t13_neg_final.json`, `work/t13_neg_final_out.txt` — the MRR table, halves, and the added-fire control.
- `t13_neg_poolrank.py` — full-pool truth rank, and the analog-candidate check for `PSIRYXWQEOZQRA`.
- `t13_neg_libcheck.py` — 0/11 keys in `data/train.parquet`.
- `t13_neg_analog.py`, `t13_neg_analsanity.py`, `t13_neg_libstats.py` — analog/library reach and the library's adduct mix.
- `t13_neg_compose.py` — hidden-set polarity: 27/400 all-negative.
- `t13_neg_region.py`, `t13_neg_guard34.py`, `work/t13_region.txt`, `work/t13_guard34.txt` — the per-list half/rank table and the rank-≤5 variant.
- Method: `n1_leakfree.md` (pricing standard), `t13_blind.md` §1 (blind region = these 11), `t12_tie.md` (flip calibration 1 flip = 0.004).
