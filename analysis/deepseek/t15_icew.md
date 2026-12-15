NO-GO

**Answers in one line.** ICE misses **0** lists, GL misses **0** lists, at the shipped `_bgt` = 1500 s (measured: ICE 487 s, GL 258 s at 400 lists). No cell-37 change is needed; the change that survives is order-only and worth exactly 0. Lists are scored in **submission-row order** — i.e. `molecule_id`-sorted, `m_005e53` first — because cell 37 builds `_ice_cands_by_mid` by iterating `_sub_orig` (L717/L795) and `build_ice_input` preserves that dict order.

## Defaults rejected

1. **Raise the cap (1500 → 2400 s) because the task says the budget may bite.** This is the default answer and it fits any budget-guarded runner; it is also t14_wild's Idea 2, already written up. Rejected because the measured job count says the cap fires on **zero** lists: ICE needs 487 s of its 1500 and GL needs 258 s of its 1500. A change that never executes is not a lever.
2. **Rescale the whole-cell time and divide by the ICE/GL budget.** t14_wild already caught this ("rough rescaled proxy lied in c13_b"), and it is what produces the "33 to ~100 lists, coin flip" range. Rejected because the cell has a *hard* cap on its own work: `ice_candidates(..., top_n=25)` bounds candidates per list at 25, so the job count is computable exactly from the 400 test rows (`analysis/deepseek/work/an_time_fc/input/test.parquet`, a local copy of the competition test split) instead of guessed.
3. **Reorder "most uncertain first" and ship it as a gain.** Fits any truncating runner. Rejected as a score: with 3.1× headroom the order never decides which list is scored. It is insurance only.

It fits **here** because this notebook's ICE/GL cost is a product of two measurable integers — candidates per list (capped at 25 by the cell) and distinct acquisition conditions per list (read off the 400 test rows) — and because a Kaggle T4 log of the *same* candidate configuration exists (`[ice 30.7s] chunk: 11 mols 543 jobs 13.1s`). No extrapolation from a different config, no whole-cell rescale.

## What the cell actually asks the runners to score

Cell 37, L769: `_ic = _ice_fuse.ice_candidates(_ranked[:25], _fms, top_n=25)` → at most **25 candidates per list**. Jobs per list = candidates × distinct `(adduct, instr, ce_bucket)` over that list's usable spectra (`molecule_jobs`, `ice_runner.py` L583-592). Both integers are bounded, so the 400-list job count is an upper bound, not a forecast.

Measured on the 400 rows of `analysis/deepseek/work/an_time_fc/input/test.parquet` with the runner's own `is_covered` / `instr_token` / `ce_bucket` / `_fw_gl_items_h1n1` rules:

| | ICE | GL (H1N1) |
|---|---|---|
| lists with ≥1 usable spectrum | 371 | 366 (+2 proxy) |
| distinct conditions per list (mean / median / max) | 1.97 / 2 / 5 | 2.09 / 2 / 3 |
| condition total over 400 | 786 | 769 |
| **hard cap on jobs (25 cands)** | **19,650** | **19,225** |
| T4 rate, Kaggle log | 543 jobs / 13.1 s = **41.5 /s** | 543 / 6.9 s = **78.7 /s** |
| model load | 13.4 s | 13.5 s |
| **time at 400 lists** | 473 + 13 = **487 s** | 244 + 13 = **258 s** |
| shipped `_bgt` | 1500 s | 1500 s |
| **lists missed** | **0** | **0** |

Rate source: `analysis/deepseek/p524_kaggle_out/casmi26-p524.log` L129/L139 — the shipping candidate configuration (543 jobs = 25 cands × 2.0 conditions × 11 lists, `n_cands 293`), on a Kaggle T4. The older 1599-job runs (145 jobs/list) bracket the same rate at 39-42 pred/s, so the rate is not sensitive to batch size; the 3000-job chunk cap keeps per-batch economics constant between 12 and 400 lists. Caveat, stated plainly: every saved log runs the 12-molecule smoke subset (L298-300 smokes when `_is_rerun` is false), so no local log shows a full 400-list ICE pass; the extrapolation is per-job and bounded by `chunk_jobs`, and the 1599-job runs test the same per-job rate at 2.9× the batch size.

Headroom: ICE has 1013 s spare (3.1× its cost), GL 1242 s (5.8×). And the spare cannot be eaten by a heavier test set: the absolute ceiling is one condition per spectrum, i.e. 1213 conditions over the 400 lists → 30,325 jobs → **731 s** at 41.5/s, still 2× inside 1500; the estimate above (19,650 jobs) is what the spectra actually produce. The only way to miss a list is a 3.1× *rate* collapse, and the 1599-job runs already test the rate at 2.9× the batch. **The budget is not the binding constraint at 400.**

The cliff, though, is real and it is why the margin matters: `chunk_jobs=3000` (`ice_runner.py` L629) ≈ 61 lists per chunk, and `flush_chunk` scores a chunk only if it completes (L697-716), so an overrun loses the whole in-flight chunk and stops — the loss is nothing or the ~61-list tail of the order, never a scattered few lists. The shipped margin buys 13 spare chunks.

## The 4-paradigm fallback, and why the clock adds nothing to it

Branch counts at 400 with the budget not binding (both runners return a score for every list that enters the loop):

| branch | lists | share |
|---|---:|---:|
| 6-paradigm (`_has_i and _has_g`) | 366 | 91.5 % |
| 5-paradigm, ICE only | 5 | 1.25 % |
| 5-paradigm, GL only (the 2 `[M+NH4]+` proxies) | 2 | 0.5 % |
| **4-paradigm fallback (L814)** | **≤27** | **≤6.75 %** |

The 27 are negative-mode-only lists (`[M-H]-` / `[M+CH2O2-H]-`) with no `[M+NH4]+` to proxy: both runners return all-null for structural reasons, at any budget. Lists with no same-formula pair never reach this branch at all — L799 `continue`s them before the branch. So the fallback population is a *coverage* number, ≤27, not a clock number; the budget contributes 0. (27 is an upper bound: it assumes each of those lists clears the same-formula-pair gate at L770. The 12-list audit's 1/12 = 8.3 % is the same order of magnitude — its 95 % interval is 0.2-38 %, so it cannot separate 27 from 33 either.)

Consequence for the queued run: **p531wsk's 400 reach is ≤27 lists, not 33-100.** At t14_wild's measured −0.00295 MRR@25 per affected list that is **+0.00020**, one ninth of a private flip — its "up to +0.0007 if ICE truncates ~100 lists" cannot happen.


## Idea 1 — more time. Rejected: price 0.

`kaggle/p531wcap`, **cell 37** — the cell body is one base64+zlib string assigned to `_E160_CELL35_Z`; patch the decoded source (`analysis/deepseek/work/t14w_cells/c37_decoded.py`) and re-encode with `base64.b64encode(zlib.compress(...))`, since the repo forbids editing `kaggle/`. Line 777:

```python
            _bgt = min(1500.0, max(120.0, (_left_now - 360.0) * 0.45)) if _is_rerun else 240.0
```

→

```python
            _bgt = min(2400.0, max(120.0, _left_now - 3000.0)) if _is_rerun else 240.0
```

- **Price.** r5 clean (116 lists, `n1_leakfree.py`): **0 fires / 0.0000 units**. The bench cannot see this arm at all — its own `missing` list names "ICE/GL member scores and their fused-margin terms" (`n1_leakfree.py` L359-360), and at 116 lists the runners cost ~150 s and ~75 s of a 1500 s cap. The required 2000-draw same-size fit-selected jitter control is **+0.0034** (measured at 300 draws, λ=0.05, `ideas3_dsv4f.md` L23; BRIEF_1213 asks for 2000 draws, same sign and size), so this arm **loses to its control by −0.0034** — the strict reason for NO-GO. At 400 the hidden price is also exactly 0, and not an extrapolation: 0 lists move from the 4P fallback to the 6P fusion, because the cap is never reached.
- **9 h margin.** `session_left_s` — the same 8.75 h formula as `_left_now`, computed at cell-37 start (L209) — is 28,478 / 28,564 / 28,718 s in the three audits, so `_left_now` at L776 is at most that and both forms return exactly 1500 / 2400: the change only removes the `0.45` strangle in a pathological run. The new form never lets ICE take more than `_left_now - 3000`, so at least 3000 s remain for GL (258 s) plus the fusion and write. Measured wall clock of a 400-row T4 run of this family is 2688 s (`p524` log) and 50 min for `p531wcap` itself (02:09:07 → 02:59:25), i.e. ~6.5 h of the 9 h cap unused, and elapsed at cell-37 start is only 2,482-2,722 s of the 31,500 s the formula allows. The change is safe; it is also inert.
- **Risk.** `max(120.0, ...)` still hands ICE 120 s if the run is late, and GL receives the same `_bgt`, so the reserve covers ICE only — tolerable because GL's own cost is 258 s.

## Idea 2 — score order. Rejected as a score; correct as insurance.

Today the lists are scored in `_sub_orig` order: L717 `for _row in _sub_orig.itertuples()`, so `_ice_cands_by_mid` is built in submission-row order, and `build_ice_input` (`fuse.py` L34) walks `cands_by_mid.items()` at L44. `submission.csv` is molecule_id-sorted (`m_005e53`, `m_006153`, …), so a truncation would drop the alphabetically last lists. Nothing about difficulty enters. The most valuable lists can go first, and the function's own docstring says so — "put the molecules you care most about first, the runner stops at its time budget" (L37-38):

```python
            _items = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=True)
```

→

```python
            def _ice_v(_m):
                _cc = {}
                for _f in _fms_by_mid.get(_m, [])[:25]: _cc[_f] = _cc.get(_f, 0) + 1
                _g = max(_cc.values()) if _cc else 1
                _n = max(1, sum(1 for _r in _qrows.get(_m, []) if _r.ionization_mode == 'positive' and _r.adduct in ('[M+H]+', '[M+Na]+')))
                return (-(_g / _n), _m)
            _ice_cands_by_mid = {_m: _ice_cands_by_mid[_m] for _m in sorted(_ice_cands_by_mid, key=_ice_v)}
            _items = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=True)
```

- **Key.** Rank 1 is locked by FUSE_KEEP1 (L817-822), so a list's only possible movement is inside its formula groups at ranks 2-25: value ≈ C(g,2) reorderable pairs for the largest group *g*, cost = g·n predictions. `g/n` is that ratio. Zero clocks spent.
- **Price.** **0.0000**, exact, on r5 (bench has no ICE/GL member scores; the 2000-draw fit-selected jitter control is +0.0034, so the arm loses by construction) and at 400 (cap has 3.1× headroom, so no list moves between branches). Both ideas share the same control statement: lambda grid untouched, 2000 draws, arm reach 0.
- **Risk.** Order-only; the runner caches per `(smiles, adduct, instr, ce)` and sorts SMILES inside each condition, so different chunk membership can only perturb batched reductions at float-noise level. Not worth a GPU slot while the cap does not bind; keep it for a run that re-tunes `chunk_jobs` or the cap *down*.

## Method and files

- Job counts: `analysis/deepseek/t15w_jobs2.py` over `analysis/deepseek/work/an_time_fc/input/test.parquet` (400 molecules, 1213 spectra), re-using `is_covered` / `instr_token` / `ce_bucket` from `ext/ahmedberatozer__casmi26-iceberg/ice_runner.py` and the H1N1 + `_fw_proxy` rules from the decoded cell 37 (L116-133).
- Rates: `analysis/deepseek/p524_kaggle_out/casmi26-p524.log` L129, L139 (543-job chunks on cuda); cross-checked against the 1599-job lines in `work/runlogs/p531{s,nl,co2}/candidate_audit.json` and `work/klogs/p482-smoke/submission_pipeline.log`.
- Cell source: `analysis/deepseek/work/t14w_cells/c37_decoded.py`; blob-decode via `work/t14w_decode37.py`.
- Branch counts: `gl_h1n1` and `n_neg_fused` in `work/runlogs/p531nl/e160_0524_strat_k1_6p_h1n1_audit.json` (12-list sample: 11 pos / 1 neg = 8.3 %, consistent to sampling noise with ≤27/400 = 6.75 %).
- Bench scope: `analysis/deepseek/n1_leakfree.py` L359-360 lists "ICE/GL member scores and their fused-margin terms" under `missing`, which is why both arms have exactly 0 reach on the 116-list r5 clean bench and lose to the +0.0034 jitter control.
- Session headroom: `session_left_s` 28,478 / 28,564 / 28,718 in `work/runlogs/p531{nl,s,co2}/*h1n1_audit.json`; `_is_rerun` true is required for both the 400-list path (L298) and the 1500 s branch (L777).
