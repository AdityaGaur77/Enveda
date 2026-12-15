NO-GO

# T16_NEWC — the popularity hail mary: is the truth the *better-known* molecule at the rank-1/rank-2 boundary?

Wrote only under `analysis/deepseek/` (`work/t16_newc_*.py`, `work/t16_newc_*.json|csv`); `kaggle/` and
`HANDOFF.md` untouched; nothing pushed, submitted, posted or downloaded.
Bench: r5 clean 116 (hold keys), `work/c13_b_parity.py` framework / `n1_leakfree.py` pricing, md5 halves,
2,000-draw same-rank jitter control on every rule. Both r5 orders were run because the answer is
order-dependent — that is the whole finding:

| order | what it is | MRR@25 on r5/116 | truth@1 |
|---|---|---|---|
| `nnpop` | `n1_leakfree` / `c13_b_parity` base: `nn + 0.25·z(pop)` | **0.3266** | 31/116 |
| `nnonly` | 4-model λ sum, no prior | 0.2667 | 23/116 |
| `san` | `z(san)` — the order the T12/T13 ledgers were measured on | **0.0688** | **2/116** |
| board | p531wcap = 0.543 | — | — |

`pop` = `log1p(substances)+log1p(pubmed)` per candidate (100% coverage of all 25 slots from
`work/r5_pool_cands2_all.parquet`, keyed `(qk, skey)`). One unit = 1/116 MRR ≈ **+0.0086 public**.

## 1. The answer: no — at the boundary the leader is already the better-documented one

`P(pop(rank1) > pop(rank2))` on the faithful `nnpop` order:

| subset | n | P(leader more documented) | Wilson 95% |
|---|---|---|---|
| all lists | 116 | 0.586 | [0.49, 0.68] |
| near-tie `|fused| < 0.5` | 51 | **0.706** | [0.57, 0.84] |
| `|fused| < 0.3` | 34 | 0.706 | [0.54, 0.87] |
| **4/4-agreement lists** | 4 | **1.000** | [0.88, 1.00] |
| lists whose truth is at rank 1 | 31 | 0.710 | [0.53, 0.89] |
| lists whose truth is at rank 2 | 7 | 0.429 (3/7) | [0.00, 0.87] |

So in the close-call regime the leader is the documented molecule at 7-in-10, and inside the exact
region where cell 41 swaps (all four V-models above the leader) it is **4-in-4**. The "swap to the more
popular rank 2" rule is a near no-op there and where it does fire (36 lists) it loses:
**−1.5000 units, 3 fix / 6 hurt, halves +1.00 / −2.50, jitter p95 −1.500, p_ge 0.073**.
Tightening does not save it (`pop2−pop1 > 1`: 24 fires, −1.50, p 0.252; `> 3`: 3 fires, 0 fix, 1 hurt).
The prior is *correctly signed*, not inverted: swapping the other way (`pop1−pop2 > 0`) prices
**−9.5000** (68 fires, 3 fix / 22 hurt), i.e. the documented candidate really is usually the right one —
which is precisely why promoting the challenger cannot pay.

## 2. The prior is a global ordering term, not a boundary tie-break — and it is already cashed

Same 116 lists, only the sort key changes: `nn` 0.2667 → `nn + 0.25·z(pop)` 0.3266 → `nn + 1.0·z(pop)`
0.3360. The prior is worth **+0.060 MRR** in the key (top-1 23 → 31 lists) and almost nothing at the
margin. It is also already present in the notebook itself: cell 37's `_fc_evidence_order` (decompressed
line 34, called on **every** list with ≥2 candidates at line 735, not in a fallback) scores

```
scores.append(-log1p(i) + 1.35 * sig + 0.0 * z_spec)      # _FC_SCALE, w_spec=0
sig = 0.75*mass_score + 0.50*consensus + 1.10*docs        # docs enters at 1.10*1.35 = 1.485
docs = 0.46*citation + 0.31*origin + 0.13*min(1,lsid/5) + 0.10*breadth
       citation = min(1, lpmid/3); origin = min(1, log1p(lotus)/2); breadth = bit_count(src_mask)/4
```

fed by `_priors = _fc_catalogue(pool_meta.parquet, pubchemlite_annotations.parquet, keys)` computed one
line earlier for the top-25 candidates of every list (a candidate missing from the table contributes
all zeros — the prior already penalises it). The harness also confirms `POP_W = 0.12` in cell 2 is dead
config (no live line reads it); the popularity prior reaches the order through `docs` instead, at a
weight that dominates the slot term.

Deep rescue (most-documented candidate of ranks 3..K → rank 1) is the only form that could reach the 20
lists whose truth sits at ranks 3-25, and it loses too: K=10 / z-gap > 2 → 24 fires, −0.1444, 1 fix /
5 hurt, halves +0.69 / −0.83, p 0.004; K=25 → 47 fires, −1.2694, p 0.003. Adding the prior where it is
already missing does not help; adding it where it is present hurts.

## 3. The trap, stated plainly: the `san` order pays the rule, and `san` is not the delivered list

On `san` (MRR 0.0688, rank-1 correct on **2 of 116** lists) the same predicate looks excellent — and
this is what a "popularity hail mary" report would otherwise have sold as a GO. Note what `san` does to
the *shipped* fire set too: `t16_pick` measures 33 fires on `san` vs 4 on `nnpop` (8×), so that order
inflates every swap rule, ours included. The third order (`nnonly`, MRR 0.2667) produces no arm-b fire
at all and cannot arbitrate.

| `san` variant | fires | units | fix/hurt | halves | jitter p95 | p_ge |
|---|---|---|---|---|---|---|
| shipped arm-b (`4/4 ∧ fused > 0`), arm b only | 28 | +1.5000 | 4 / 1 | +1.50 / 0.00 | +1.500 | 0.107 |
| *(the full shipped 33-fire set incl. arm a prices +1.4762 — `t16_pick`)* | 33 | +1.4762 | 4 / 2 | — | — | 0.072 |
| union `4/4 ∧ (fused > 0 ∨ pop2>pop1)` | 28 | +1.5000 | 4 / 1 | identical | — | — |
| **gate `4/4 ∧ fused > 0 ∧ pop2>pop1`** | 11 | **+2.0000** | 4 / 0 | +1.50 / +0.50 | +1.000 | **0.0005** |
| pop-gap only (`pop2>pop1`) | 11 | +2.0000 | 4 / 0 | +1.50 / +0.50 | +1.000 | 0.0020 |

The gate keeps exactly the 4 fixes and drops the 1 break, i.e. it picks the **best possible** 11-subset
of the 28; exact null over all C(28,11) = 21,474,180 subsets: **P(units ≥ +2.00) = 0.0114**, null mean
+0.5893. That is a real selection, not shrinkage — on that order.

Three facts kill it anyway:

1. **The incremental price is +0.5 units, not +2.0** (+1.5000 → +2.0000) = **+0.0043 public**, and it is
   one list (the one break it removes). The other 7 kept fires are truth-absent, worth 0.000.
2. **The same gate on the faithful order deletes the only list it is trying to fix.** On `nnpop` the
   gate fires **0** and among the 4 arm-b fires it removes is `BZUDVELGTZDOIG` (truth@2, Δ +0.500) —
   that list's truth is the *rarer* molecule, `gap = −6.28`. The population of 4/4-swap targets is, by
   construction of the shipped key, the *less* documented candidate.
3. **Direction.** The gate is a pure filter: it can only shrink arm b (28 → 11 on `san`, 4 → 0 on
   `nnpop`). The board's own evidence points the other way — `wcap` earned +1 flip purely by *raising*
   the arm-b caps 15 → 30 (BRIEF 1212B L2-4), and wcu/wc50/wc50n (even wider) never lost. A rule that
   deletes 60% of arm-b fires is a bet against the team's most recently validated lever.

## 4. The two ideas (both rejected)

### Idea 1 — pop gate on arm b (the only form with any positive price)

Cell **41**, line **164**. Old text:

```
            if arm == 'b' and not fused > 0:
```

New text (the pop table has to be built in the same cell; one cached read, no new dataset):

```
            if arm == 'b' and not (fused > 0 and _c2_pop.get(key(c), -1.0) - _c2_pop.get(key(lead), -1.0) > 0):
```

with, once, before the list loop:

```
try:
    import glob as _c2glob
    _c2_popf = sorted(_c2glob.glob('/kaggle/input/**/casmi26-pubchem-popularity-prior/pool_popularity.csv',
                                   recursive=True))[0]
    _c2_pdf = _c2pd.read_csv(_c2_popf, usecols=['inchikey14', 'pop'], dtype={'inchikey14': str})
    _c2_pop = dict(zip(_c2_pdf.inchikey14, _c2_pdf['pop'].astype(float)))
except Exception:
    _c2_pop = {}
```

*(`key` is cell 41's own identity function, `_c2_chem()[1]`; a missing table or key gives gap 0, i.e.
silence, so the current behaviour is the failure mode.)*

- **Price:** +0.5000 units = **+0.0043 public** on `san` (+1.5000 → +2.0000), exact C(28,11) subset null
  p = 0.0114, best-possible subset. On `nnpop` the gate is a net **0.0000** — but only because it drops
  the +0.5000 fix (`BZUDVELGTZDOIG`) and the −0.5000 break (`IODMEDPPCXSFLD`) together, taking arm b
  from 4 fires to 0.
- **Risk:** (a) it deletes 17 of 28 arm-b fires, against the cap-widening direction that produced the
  current best; (b) the in-kernel join is `pool_popularity.csv` by InChIKey14 (10-19% of the *bench*
  top-2 slots — a different pool universe from the r5 build — and 73% value agreement with the bench
  `pop` where both exist), so the shipped gate is not the priced object; (c) the entire positive price
  lives on a base order whose rank-1 is wrong 98% of the time; (d) the bench encodes "undocumented" as
  `pop = 0` (pool/COCONUT rows) while the CSV join encodes it as a *missing key*, so the gate can fire on
  a documented challenger over an undocumented leader in a way the bench never priced.
- **Verdict:** do not ship. Price is +0.0043 with a symmetric downside on the 0.543 kernel.

### Idea 2 — the "free" union form, for completeness

Cell **41**, line **164**. Old: `            if arm == 'b' and not fused > 0:`
New: `            if arm == 'b' and not (fused > 0 or (_c2_pop.get(key(c), -1.0) - _c2_pop.get(key(lead), -1.0) > 0)):`

- **Price: exactly 0.0000 on both orders, byte-identical submission.** On `nnpop` the pop-agreeing 4/4
  set is empty; on `san` all 11 pop-agreeing lists already pass `fused > 0`, so the union is the shipped
  set. It buys nothing and its only effect is to widen the fire set if the hidden order ever disagrees
  with both proxies.
- **Risk:** none measurable; also no upside.

## 5. What would flip this

- A proxy order *stronger* than `nnpop` (the delivered lists are at 0.543, both r5 orders are floors at
  0.33 and 0.07). More base strength means the boundary leader is right more often, so the sign can only
  get worse, not better.
- Or the prior in the *key* rather than at the margin: `nn + 1.0·z(pop)` beats `nn + 0.25·z(pop)` by
  +0.0094 MRR on r5 (0.3360 vs 0.3266, top-1 unchanged at 31/116). In the notebook that is the cell-37
  knob `1.10*docs` / `_FC_SCALE = 1.35` (raise the docs term, lower the `-log1p(i)` slot term), not a
  cell-41 swap — worth a separate probe if a slot frees up, but it is outside this task's edit surface
  and it risks the `lock_r1` behaviour (`order[0] > 3` → force the original leader back to rank 1).

Reproduce: `work/t16_newc_step2.py` (boundary table), `step4.py` (Wilson CIs, both orders),
`step3.py` (all forward/inverse/deep prices, `t16_newc_prices.json`), `step10.py` (shipable gate
variants + in-kernel source check, `t16_newc_prices4.json`), `step12.py` (exact subset null,
`t16_newc_prices5.json`), `step11.py` (order strength, MRR per order).
