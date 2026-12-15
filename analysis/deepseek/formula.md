# FORMULA — predict the molecular formula from MS/MS, then restrict the deep PubChem tier

Read: `TASK_FORMULA.md`, `absent.md` (the bucket this attacks), `big_depth.md` (the 5-slot merge and the
622-rank baseline), `adduct1_notes.md` (same-formula = same mass), `HANDOFF.md` §p28formula (2088) and
§adduct1 (1620-1622), `analysis/formula/README.md`.

## Verdict: **NO-GO**

Two independent blockers, both measured on the 100 held-out timsTOF class-3 truths of the `big_depth` bench:

1. **The predictor is not good enough — and it is worse than a free prior.** A SIRIUS-style fragment-subformula
   explanation score ranks the true formula **top-1 in 5/100 windows** (5 % [95 % CI 1-10 %]) and **top-3 in
   35/100** (35 % [26-45 %]), median formula rank **5 of ~31**. Simply taking *the most populated formula in the
   ±10 ppm window* — no spectrum, no model — gets **70 % top-1 / 90 % top-3** on the same windows. The MS/MS score
   is 14× worse at top-1 than counting isomers, because it systematically prefers **rare** formulas (the predicted
   group has median 16 keys when wrong; the truth's group has median 5,004).
2. **Even a perfect formula oracle is below the bar.** With the *true* formula handed to the ranker, the truth moves
   only from median rank **622 → 254**, and the 5-slot merge gain is **+0.0072 [+0.0024, +0.0138]** (model) /
   **+0.0080 [+0.0027, +0.0144]** (blend) — at the +0.008 tie band, **half** of the +0.015 gold bar. Reaching +0.015
   needs **2.07× the perfect-formula ceiling**. The reason is structural: the truth-formula subgroup holds a median
   **5,004 unique keys** (48.8 % of the window), so "restrict to the formula" removes the other ~37 formulas and
   still leaves thousands of same-formula isomers.

The realizable version is **worse than doing nothing**: restricting to the predicted top-1 formula keeps the truth
in only 5/100 windows and earns **+0.0000** through the slots (vs **+0.0048** for the unrestricted tier); top-3 keeps
35/100 and earns **+0.0027**. Restriction *destroys* 9 of the 10 truths that the full tier already had inside 25.

The step-5 gate ("if GO: exact patch") is not met. No cell was written; everything here is measurement code under
`analysis/deepseek/`.

---

## 1. What this tests, and what differs from p28formula / adduct1

| prior work | what it did | why this is different |
|---|---|---|
| **p28formula** (`HANDOFF` 2088; ref `59029279`; `kaggle/tools/watch_submit_1128.py:32-33`; `analysis/formula/README.md`) | the formula was **given**, not predicted: the 11-27 forensics showed every visible test spectrum duplicates an `enveda-180` train row, so that row's `molecular_formula` was taken as the test molecule's formula. `_FT_MODE='hybrid'` then dropped incumbent candidates whose formula ≠ that known formula and backfilled 25 slots from same-formula `enveda-180` structures. Applied at the **library** stage. | p28formula never predicts a formula and never touches the deep PubChem ±10 ppm tier. It also had the formula for free (a leak), so its 0.509 measures slot hygiene only. This job asks the open question: **can the formula be recovered from the MS/MS and used to shrink a 14 k-row tier?** |
| **adduct1** (`analysis/deepseek/adduct1_notes.md`; `HANDOFF` 1620-1622) | a rank-1 **mass/adduct verification** check. Measured 95.6 % of rank-1 errors are same-formula isomers, same formula ⇒ same mass (spread 0), lists already mass-windowed (99.8 % of rank-1 inside 10 ppm), fire rate 0.2 %. | adduct1 verifies one candidate against the precursor mass and proves a mass check cannot separate isomers. This job is the constructive inverse: **predict the formula de novo from the fragments, then restrict the tier**, and measures whether that escapes the isomer wall. (It does not — it hits the same wall from the other side.) |

New measurements contributed here: (a) the formula-group census of the deep tier (the tier is not "many formulas
scattered", it is one huge formula group plus a tail); (b) the first accuracy number for a SIRIUS-style subformula
explanation score on this data; (c) the oracle and realizable restricted-rank distributions and their 5-slot MRR.

---

## 2. The window is not many formulas — it is one huge formula group

`work/formula_groups.json` (`formula_groups.py`, 100 windows, 112 s): every row of the ±10 ppm window parsed with
RDKit `CalcMolFormula`, grouped by formula.

| quantity (per window) | p10 | p50 | p90 | mean |
|---|---:|---:|---:|---:|
| PubChem rows in the ±10 ppm window | 9,826 | **14,034** | 19,390 | 15,103 |
| unique raw keys | 8,069 | **11,534** | 15,310 | 12,346 |
| distinct formulas | 22 | **31** | 51 | 38.8 (range 5-101) |
| keys with the **truth** formula | 755 | **5,004** | 14,307 | 6,631 |
| truth formula's share of keys | 23.2 % | **48.8 %** | 79.5 % | 49.4 % |
| truth's popularity rank among its same-formula isomers | 452 | **1,708** | 3,543 | 2,898 |

- The truth formula is the **largest** formula group in **70/100** windows.
- The truth formula alone has **> 25 keys in 100/100** windows and **> 1,000 keys in 87/100**.
- Best case: 2,241 keys / 5 formulas / truth group 85 keys (share 2.1 %). Worst case: 31,211 keys / truth group
  29,903 keys (share 96.2 %).

So the task premise is right — a ±10 ppm window holds ~39 formulas — but the operative fact is the complement:
**the truth's own formula is the biggest slice of the window.** Deleting the other formulas halves the tier; it does
not make it small.

---

## 3. The formula predictor: SIRIUS-style fragment subformula explanation

`formula_bench.py` (`work/formula_bench.json`, 100 molecules, 278 s / 8 workers):

1. same window rows and same held-out `sanpier` spectrum model as `big_depth_bench.py`; one entry per raw key
   (max model score), with the RDKit formula of that structure and its PubChem popularity;
2. candidate formulas = the distinct formulas among those keys (~31 per window);
3. each candidate formula gets an explanation score from the molecule's own MS/MS:
   peaks of the `[M+H]+`/`[M-H]-` spectra are neutralised by the adduct shift; a peak is explained by formula F if it
   matches any sub-formula of F (all non-H count combinations, H solved by rounding) within max(3 mDa, 10 ppm);
   `raw = Σ explained intensity / Σ intensity`, `adj = raw − null`, where null is the same statistic on uniform
   random neutral masses over the observed span (64 draws/spectrum, fixed seed) — the standard complexity correction;
4. the truth formula's rank among candidates, then the truth's rank in the tier restricted to the predicted
   top-1 / top-3 formulas.

| ranker | top-1 | top-3 | top-5 | top-10 | median |
|---|---:|---:|---:|---:|---:|
| MS/MS explanation, **adj = raw − null** | **5 %** [1, 10] | **35 %** [26, 45] | 54 % [44, 63] | 72 % | **5** |
| MS/MS explanation, raw | 1 % [0, 3] | 7 % [2, 12] | 19 % [12, 27] | 51 % | 10 |
| **largest formula group** (free prior) | **70 %** [61, 79] | **90 %** [84, 95] | 94 % | 100 % | **1** |
| random among ~39 formulas | 2.6 % | 7.7 % | 12.9 % | 25.6 % | 19.5 |

Caveat: **9/100** windows have no `[M+H]+`/`[M-H]-` spectrum at all (only dimer adducts such as `[2M+Na]+`), so the
score is `−9` for every formula there and the order is alphabetical. Excluding them the predictor is 5.5 % top-1 /
38.5 % top-3 — the conclusion does not change.

### Why the score fails: saturation + a bias to rare formulas

- **It saturates.** Across all 3,544 evaluated candidate formulas, **60.7 % score > 0.7** and 34.4 % > 0.8; the
  best formula in a window has p50 0.872, and the truth sits only **p50 0.034** below the best (p90 0.07). Every
  isobaric formula explains most of the fragments, so the score has almost no dynamic range — 35 % top-3 is what a
  near-tie looks like.
- **It prefers rare formulas.** The predicted top-1 formula group has median **16 keys** when the prediction is wrong
  and **5,837** when it is right (i.e. only when it happens to be the truth's big group). 60/100 windows get a
  predicted group with **< 50 keys**. The truth's group is a median 5,004 keys. The score's preference for the small
  sub-formula grid is the opposite of the one prior that works on this data.
- **It is right exactly where restriction is useless, and wrong exactly where restriction would pay** (§5).

---

## 4. Truth rank in the restricted tier

Same 100 molecules; `rank_model_*` = held-out spectrum scorer, `rank_blend_*` = frozen `z(model)+0.15·pop`.
"survives" = the truth formula is in the restricted set (otherwise the truth is dropped and scores 0).
Slots are the shipped merge: a tier rank `r ≤ 5` is emitted at output rank `2r`, so `gain = 0.4 × (796/897) × MRR5`.

| restriction | truth survives | median rank | ≤5 (of 100) | ≤25 (of 100) | MRR@25 | MRR5 | **5-slot gain** |
|---|---:|---:|---:|---:|---:|---:|---:|
| none (full tier, model) | 100 | **622** | 4 | 10 | 0.0302 | 0.0135 | **+0.0048** [+0.0004, +0.0108] |
| none (full tier, blend) | 100 | 492 | 3 | 11 | 0.0235 | 0.0088 | +0.0031 [0.0000, +0.0080] |
| none (full tier, popularity) | 100 | 3,292 | 1 | 2 | 0.0039 | 0.0017 | +0.0006 |
| **truth formula only (oracle), model** | 100 | **254** | 7 | **18** | 0.0486 | 0.0204 | **+0.0072** [+0.0024, +0.0138] |
| truth formula only (oracle), blend | 100 | 216 | 9 | 19 | 0.0519 | 0.0224 | +0.0080 [+0.0027, +0.0144] |
| **predicted top-1 formula, model** | **5** | 138 | 0 | 1 | 0.0005 | 0.0000 | **+0.0000** [0, 0] |
| **predicted top-3 formulas, model** | **35** | 460 | 1 | 4 | 0.0159 | 0.0075 | **+0.0027** [0, +0.0071] |
| predicted top-3 formulas, blend | 35 | 309 | 1 | 5 | 0.0168 | 0.0075 | +0.0027 [0, +0.0071] |

Paired per-molecule deltas vs the unrestricted tier: oracle **+0.0025 [+0.0004, +0.0052]** (wins 4, loses 0);
top-1 **−0.0048 [−0.0108, −0.0004]** (wins 0, loses 4); top-3 **−0.0021 [−0.0060, 0]** (wins 0, loses 2).

**The ceiling is the head line:** even with zero formula error, the 5-slot gain is +0.0072/+0.0080. The bar is
+0.008 (tie band) and +0.015 (gold); the tier needs `MRR5 ≥ 0.0423` to reach +0.015, which is 2.07× the
perfect-formula ceiling. And the ceiling is not attainable: the realizable top-1 restriction scores 0.

---

## 5. Why it fails at both ends — the decisive cut

Split the 100 windows by the truth formula's share of the window
(`formula_oracle_split.py`):

| truth-formula share | n | full-tier gain | oracle gain | predicted-top-3 gain | MS/MS top-1 | truth formula is biggest group |
|---|---:|---:|---:|---:|---:|---:|
| 0-25 % | 27 | **+0.0177** | **+0.0268** | +0.0099 | **0.00** | 0.04 |
| 25-50 % | 24 | +0.0000 | +0.0000 | +0.0000 | 0.04 | 0.83 |
| 50-75 % | 19 | +0.0000 | +0.0000 | +0.0000 | 0.11 | 1.00 |
| 75-100 % | 30 | +0.0000 | +0.0000 | +0.0000 | 0.07 | 1.00 |

- **All of the oracle gain comes from 7 windows** (`DFYGTTYDDCYISX`, `DNKJDVGELQHABD`, `JYXCOOHJWASZGT`,
  `MRUNOWWCFGFQIB`, `RHVXAJJIKLIMOT`, `YWNGGGBVJDFGPF`, `ZSAKFWCZHBMQEH`) where the truth formula is a **small
  minority group** (share 2-20 %, total oracle 5-slot RR 2.04 = +0.0072). In **7/7** of them the truth formula is
  *not* the largest group, so a size prior cannot find them; the MS/MS predictor's top-1 is **0/7** correct there.
- **The 5 windows where the MS/MS predictor is right** (`FEEYXADNIDCEGT`, `HLFQWQUILRCQPB`, `LASXFMABOPBIFG`,
  `VCFKJIKMBFMOPW`, `YHMDAVMLFPOCNB`) all have truth share 45-95 % and are all windows where the truth formula is
  already the largest group. Their restricted ranks are 20, 121, 138, 766 and 2,478 — **0/5 inside a slot**.
- Restriction drops **9 of the 10** full-tier ≤25 truths (top-1) and **6 of 10** (top-3).

This is the clean statement of the mechanism: the restricted rank is only useful where the truth formula is a small
group, and those are exactly the windows where the fragment score is wrong; where the score is right, the truth
formula is so populous that its own isomers still bury the truth at rank 20-2,478.

---

## 6. Relation to the absent bucket and the bar

- `absent.md`: the hidden absent bucket is **38.8-44 %** of molecules, worth a **+0.388** board ceiling; the
  +0.008 tie band requires 5.31 % of the bucket recovered at rank 1; +0.015 requires 9.96 %.
- The perfect-formula channel measures **+0.0072** at 5 slots = **1.9 %** of the bucket, below the tie band. The
  realizable predictor measures **+0.0000** (top-1) or **+0.0027** (top-3), i.e. *negative* value against the
  unrestricted tier's +0.0048.
- The same-formula wall is the one `adduct1` measured from the verification side (95.6 % of rank-1 errors are
  same-formula; same formula = same mass). Here: same formula = a median 5,004-key subgroup, and the truth's rank
  inside that subgroup is median 254. **Formula is not the axis that separates the truth from its isomers.**

---

## 7. What would have to be true for a GO (none of it is)

| requirement | measured | needed |
|---|---|---|
| formula predictor top-1 | 5 % | ≥ 70 % (to match the free size prior) |
| truth-formula subgroup sweep | p50 5,004 keys | ≤ 25 keys (so the tier shrinks to a slot-sized set) |
| oracle 5-slot gain | +0.0072 | ≥ +0.008 (tie band), ≥ +0.015 (gold) |
| within-formula rank of the truth | median 254, ≤5 in 7/100 | ≤5 in enough windows to fill slots |

A better formula predictor cannot fix (2)-(4). Only a **within-formula isomer ranker** could, and that is the
`big_depth` channel already measured at +0.0048 and the same-formula problem `adduct1` closed.

---

## 8. Files (all measurement code; no notebook change)

| file | what it is |
|---|---|
| `formula_groups.py` → `work/formula_groups.json` | formula-group census of all 100 ±10 ppm windows (§2) |
| `formula_bench.py` → `work/formula_bench.json` | per-molecule formula predictor + restricted/oracle ranks (§3-4), 278 s at 8 workers |
| `formula_analyze.py`, `formula_stats.py` | tier tables and rank distributions |
| `formula_ci.py` → `work/formula_ci.txt` | bootstrap CIs, paired deltas vs the full tier, largest-group baselines |
| `formula_final.py` → `work/formula_final.txt` | 5-slot gain per tier, per-molecule wins/losses, bar test |
| `formula_oracle_split.py`, `formula_sizebias.py`, `formula_mechanism.py`, `formula_usable.py` | the §5 decomposition, the rare-formula bias, usable-spectrum check |
| `formula_peek.py`, `groups_peek.py` (as `formula_groups_peek.py`), `peek_bench.py`, `formula_smoke_peek.py` | inspection helpers |

Reproduce (Windows, from `C:\Users\adity\Downloads\Enveda`):

```
py -3.14 -X utf8 analysis\deepseek\formula_groups.py     # 102 s
py -3.14 -X utf8 analysis\deepseek\formula_bench.py --limit 0 --workers 8   # 278 s
py -3.14 -X utf8 analysis\deepseek\formula_ci.py
py -3.14 -X utf8 analysis\deepseek\formula_final.py
py -3.14 -X utf8 analysis\deepseek\formula_oracle_split.py
```

`py -3.14` is used because RDKit lives there. `formula_bench.py` writes `work/formula_bench.json`; the run is
leak-free by construction (held-out `best_validation_model.pt`, held-out class-3 truths), and the window is centred
on the truth's neutral mass as in `big_depth_bench.py` — the same convention as the 622 baseline it is compared to.
