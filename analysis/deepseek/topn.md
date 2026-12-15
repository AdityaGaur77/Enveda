# TOPN — exp367's rerank window 25 → 40, measured on the MSG-leak-controlled bench

## VERDICT

| question | verdict |
|---|---|
| `min_covered` 1 vs 2 | **NO-GO (no-op)** — byte-identical results everywhere; `rerank_multi` floors the gate at 2 (`max(2, min_covered)`), so 1 and 2 are the same code path. +0.0000 on every population, same rank-1 counts. |
| top_n 40 at λ `[0.5, 0.5]` (the one-change window patch) | **NO-GO** — MRR CI is positive (NOT_TRAIN +0.0048, CI [+0.0014, +0.0076]) but **fix:break = 0:2 rank-1** vs the shipped rule: the pre-registered ≥ 2 gate fails. The MRR comes from 93 truths entering the top 25 from the 26–40 headroom while 2 rank-1s break and 3 truths slide out. |
| top_n 40 at λ `[0.5, 1.0]` (one-change patch ships λ + window) | **GO** — NOT_TRAIN **+0.0171**, 95 % CI **[+0.0083, +0.0262]**, fix:break 15:7 = 2.1; CLEAN +0.0182 [CI +0.0089, +0.0284], 9:4 = 2.2. All three lam_leak gates pass (CI lower > 0 on the primary population, ≥ 2:1, clean confirmation positive). |

The λ-only change at top 25 (`[0.5, 1.0]`) is itself a GO (lam_leak.md: NOT_TRAIN +0.0128, CI [+0.0030, +0.0231],
20:9 = 2.2); the window adds **+0.0043 (NOT_TRAIN) / +0.0080 (CLEAN)** on top of it. Honest board expectation
for the combined patch: **+0.004 … +0.008** (one or two molecules), on top of whatever the λ change alone does.

## 1. Setup

Bench rebuilt at a 40-candidate window (`lamleak_build.build(40)` + the same MSG InChIKey-14 tagging; 
`work/lamleak/bench40.json`): 1,387 molecules → **NOT_TRAIN 541** (truth has no MassSpecGym train row) /
**CLEAN 394** (truth not in MSG under any fold). Headroom being monetized: truths sitting at ranks 26–40 =
102 (NOT_TRAIN) / 89 (CLEAN). Arms use `gl_fuse.rerank_multi` with cols `[metfrag(ice stand-in), glacier]`
(kz's literal `[ice, gl]`); all deltas, fix/break counts and paired bootstraps (10k, seed 20261201) are
molecule-paired **against the shipped kz arm** (`[0.5, 0.5]`, top 25, min_covered 2). Two window variants:
- `full` — both re-scorers score all 40 candidates (what exp367's 3-edit cell does);
- `mask` — ranks 26–40 carry **no model scores** (exactly what a one-change patch produces: kz builds the
  runner input from `ice_candidates(..., top_n=25)`, so ranks 26–40 enter the window uncovered, z = 0).

Raw output: `out_class3/topn_run.json`; run script `topn_run.py`.

## 2. Results (MRR@25, deltas vs the shipped kz rule)

| arm | ALL (n=1387) | NOT_TRAIN (n=541) | CLEAN (n=394) | fix:break (NOT_TRAIN) |
|---|---|---|---|---|
| shipped: t25 [0.5, 0.5] | — | — | — | — |
| t25 [0.5, 1.0] (λ only) | +0.0281 | **+0.0128** [CI +0.0030, +0.0231] | +0.0102 [−0.0004, +0.0216] | 20:9 = 2.2 |
| t40 [0.5, 0.5] full | +0.0410 | +0.0355 [+0.0259, +0.0452] | +0.0374 [+0.0261, +0.0494] | 0:1 |
| t40 [0.5, 1.0] full | +0.0954 | +0.0669 [+0.0487, +0.0860] | +0.0692 [+0.0486, +0.0921] | 34:7 = 4.9 |
| **t40m [0.5, 0.5] mask (patch)** | +0.0021 | +0.0048 [+0.0014, +0.0076] | +0.0079 [+0.0056, +0.0102] | **0:2 — gate fail** |
| **t40m [0.5, 1.0] mask (patch)** | +0.0305 | **+0.0171 [+0.0083, +0.0262]** | **+0.0182 [+0.0089, +0.0284]** | **15:7 = 2.1** |
| t25 minc1 (= t25 minc2) | +0.0000 | +0.0000 | +0.0000 | 0:0 |
| t40 minc1 (= t40 minc2) | +0.0410 | +0.0355 | +0.0374 | 0:1 |

Mechanism counts vs the shipped rule (NOT_TRAIN): the masked [0.5, 1.0] arm moves **93 truths into the top 25**
from the 26–40 headroom (3 out) and re-decides 15 rank-1s for / 7 against. Why the full-coverage variant is
much larger: there the runners score ranks 26–40 too, so the model evidence reaches the new headroom directly;
with the one-change patch the 26–40 seats are unscored and only rise when the covered members' within-group
z is negative. The gap between `t40 full` and `t40m` (+0.0355 → +0.0048 at [0.5, 0.5] on NOT_TRAIN) is exactly
the price of shipping it as one change; at [0.5, 1.0] the λ term keeps the covered members' z disciplined and
the masked window keeps a positive, gate-passing increment (+0.0043 NOT_TRAIN / +0.0080 CLEAN over λ-only).

## 3. The exact one-change patch for `kaggle/p514-kz/casmi26-p514-kz.ipynb` (the GO arm)

One contiguous replacement in the fusion cell (code-cell index 25); **`old` occurs exactly once** in the
notebook (verified by deriving it from the notebook text itself: whole-file count 1, per-cell sum 1; all cells
compile after the patch). Verifier: `analysis/deepseek/topn_patch_check.py`; both strings saved verbatim in
`out_class3/topn_patch.json`.

`old` (the fusion cell's per-molecule rerank block, exact text from the notebook):

```python
                _top25 = _cands[:25]
                _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))
                _base_scores = [1.0 / (i + 1) for i in range(len(_top25))]
                _ice_m, _gl_m = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
                _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms,
                                               [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}],
                                               [0.5, 0.5], top_n=25, min_covered=2)
                _reordered = [_top25[i] for i in _order]
                if _reordered != _top25:
                    _n_reranked += 1
                    if _reordered[0] != _top25[0]:
                        _n_r1_moved += 1
                _new_preds.append(_sep.join(_reordered + _cands[25:]))
```

`new`:

```python
                _top25 = _cands[:40]
                _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))
                if len(_fms) < len(_top25):   # ranks 26-40 have no stored formula yet
                    _fms = _fms + [_fm40(s) for s in _top25[len(_fms):]]
                _base_scores = [1.0 / (i + 1) for i in range(len(_top25))]
                _ice_m, _gl_m = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
                _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms,
                                               [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}],
                                               [0.5, 1.0], top_n=40, min_covered=2)
                _reordered = [_top25[i] for i in _order]
                if _reordered != _top25:
                    _n_reranked += 1
                    if _reordered[0] != _top25[0]:
                        _n_r1_moved += 1
                _new_preds.append(_sep.join(_reordered + _cands[40:]))
```

plus a 6-line `_fm40` helper defined once immediately above the molecule loop
(`_new_preds, _n_reranked, _n_r1_moved = [], 0, 0`), included in `out_class3/topn_patch.json`
(`new_with_helper`). Notes: `_base_scores` and the validation/tail lines are window-length-agnostic; the
candidate-set validation the cell already runs still holds (the tail splice moves 25 → 40 with the window).
Ranks 26–40 enter the window unscored (z = 0) — that is the arm measured above; exp367's full-coverage
version (runners scoring all 40, `ice_candidates(top_n=40)`) is a ≥3-edit change and is NOT this patch.

## 4. Caveats

1. Proxy candidate list (PubChem tier by popularity) and a MetFrag-lite stand-in for ICEBERG — the ICE-side
   read is indirect; the GLACIER side is the real scorer.
2. Bench truths are library compounds; the 26–40 headroom population (102/89) is where the window earns, and
   on the real 0.514 lists the top-25 formula groups are long (61/117 molecules have the rank-1 group spanning
   the whole top 25), so group slots at 26–40 exist and the mechanism transfers structurally.
3. The λ part carries lam_leak.md's own GO and its caveats (GLACIER-side weight; expect ~30 % of the bench
   size on real lists). The window increment measured here (+0.0043/+0.0080) is the *new* information.
4. `min_covered` 1 vs 2 is settled by code inspection alone (`max(2, min_covered)` in `rerank_multi`) — the
   bench merely confirms it. Do not spend anything on it.

## Files
- `analysis/deepseek/topn_run.py` → `out_class3/topn_run.json`, `work/lamleak/bench40.json`
- `analysis/deepseek/topn_patch_check.py` → `out_class3/topn_patch.json` (old/new verbatim, uniqueness, compile)
- Builds on: `lam_leak.md`, `lamleak_build.py`, `lamleak_run2.py`, `p514_diff.md`
