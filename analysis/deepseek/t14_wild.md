MAYBE

## Defaults rejected

1. **Retune a fusion weight (`pos_lams`/`neg_lams`).** Fits any rank-fusion project and is the obvious pick, but the 6-paradigm weights are unobservable on r5: the bench has no ICE/GL scores at all, so only the 4-paradigm vector can be evaluated and any 6P number would be an assertion.
2. **Open the arm-b cap again / add the V10 guard.** Board queue (`wc50`, `wcu`, `wcg`, `wcg15`, …), already priced, and BRIEF 12-13 forbids re-proposing it.
3. **Widen the analog channel (`ANALOG_DUMP_K`, the 50 % eligible cut).** Fits any analog-retrieval pipeline; on r5 there is no analog channel, no `analog_cands.json` for r5 keys, and the channel needs a library that contains r5's own answers, so it can only be asserted, never priced.

It fits **here** because this notebook has one branch that a 116-list run cannot enter and a 400-list run can — the 4-paradigm fallback for lists whose ICE/GL score never arrived — and the r5 bench sits *entirely* inside that branch, so the unpriceable part (which lists, how many) and the priceable part (what the branch does to a list) separate cleanly. It is also the only place where a cell-37 constant is compared against a *count of lists* rather than against one list.

## The class, and the only second instance outside cell 41

`wcap` gained its +0.004 by lifting a global top-K over a ranking of **lists** (arm-b caps 15→30). On r5 the non-weak slice had only 7 eligible lists, below both caps, so that half of the lever had zero reach there (the weak slice had 17, which is why 15→30 already moved two weak lists and cost −0.50 on the proxy). The property is not "a cap" — it is a **cross-list selection whose eligible count grows with the number of lists while its constant does not**.

Cell 41 owns the only *cap* of that shape. Outside cell 41 the pipeline has exactly one more member of the class, and it is not a cap but a **wall-clock budget**: cell 37 hands one budget value to both ICE and GL for the whole test set,

```python
_bgt = min(1500.0, max(120.0, (_left_now - 360.0) * 0.45)) if _is_rerun else 240.0
```

and `run_ice`/`run_gl` score molecules until it expires — the runner "stops at budget_s (checkpointing out.json after every chunk); the subprocess is killed at budget_s + grace_s as a last resort and whatever out.json holds is used" (`ext/ahmedberatozer__casmi26-iceberg/fuse.py` L65-66). A budget therefore covers a **fixed number of lists** while the eligible count is the hidden set size. Lists that fall out reach line 814 and get the 4-paradigm `neg_lams` fallback instead of the 6-paradigm fusion.

## Every count / top-k / budget constant outside cell 41

Unit matters more than size: only **per-run** and **cross-list** constants can bind at 400 and not at 116. `S` = per spectrum, `M` = per molecule, `L` = per list, `R` = per run.

| unit | constant | value | site | can it bind at 400 but not 116? |
|---|---|---|---|---|
| R | **ICE+GL wall budget `_bgt`** | 1500 s (240 s commit) | c37 L777 | **the only live candidate** — see below |
| R | `_left_now` session reserve | 8.75 h − 300 s | c37 L776 | only if the run slows; it shrinks `_bgt` |
| R | `TIME_GUARD_HOURS` | 7.5 | c02 L19 | no |
| R | `PHYSICAL_POST_SECONDS` | 1500 | c02 L22 | no |
| R | `N1C_DL1_BUDGET_S` / `_SESSION_S` | 1800 / 8.2 h | c02 L74-75 | only if the run slows |
| R | `P5_TAIL_BUDGET_S` / `_SESSION_S` | 5400 / 8.0 h | c02 L80-81 | only if the run slows |
| R | `FR325_BUDGET_S` / `_SESSION_S` | 2400 / 8.2 h | c02 L84-85 | only if the run slows |
| R | `APRIOR_BUDGET_S` / `_SESSION_S` | 1500 / 8.65 h | c02 L96-97 | no — 400 lists cost 102 s |
| R | `UNIQ_BUDGET_S` / `UNIQ_FP_BUDGET_S` / `_SESSION_S` | 1800 / 1200 / 8.75 h | c02 L112-114 | only if the run slows |
| R | `NPX_BUDGET_S` / `_SESSION_S` | 1200 / 8.72 h | c02 L126-127 | no |
| R | `E180X_BUDGET_S` / `_SESSION_S` | 900 / 8.80 h | c02 L132-133 | no — 1.7 s for 400 |
| R | `ANALOG_LOOP_CAP_S` / `MAX_HOURS` / `END_HOURS` | 2700 / 6.5 / 7.25 | c33 L22-23 | possible; no deadline audit exists in dump mode |
| R | `P5_FAST_BUDGET_S` / `P5_MERGE_S` | 1800 / 900 | c19 L9, L11 | only if the run slows |
| **X** | **`_an2_elig` fraction cut** | `round(0.5 · n)` | c37 L324 | binds at both — a fraction, 53→26 at 400 |
| X | arm a cap / arm b caps / `[:30]` slices | 15 / 15,30 / 30 | **c41** — excluded | — |
| L | `_top25_by_mid […] = _cands[:25]`, `_top25 = _cands[:25]` ×2, `_keys … cs[:25]`, `_lst[:25]`, `_ranked[:25]`, `_fms[:25]`, `ice_candidates(top_n=25)`, `_rest top_n=len(_rest)` | 25 | c37 L297, 714-820 | no — lists are already ≤ 25 |
| L | `min_covered` in `rerank_multi` | 2 | c37 L820 | no |
| L | `_an2` insert slots 1-2, `_pra ≥ -0.5`, `_an2_tau` | 0.80 | c37 L310-348, 748 | no |
| L | `_F3_KEEP` / `_F3_MIN_PEAKS` / `_F3_MAX_CAND` | 2 / 3 / 25 | c20 L13-15 | no |
| L | `_P5_CAP` | 25 | c19 L12 | no |
| M | `EXTLIB_K` | 4 | c02 L57 | no — 0 extlib hits on the 400 |
| M | `OUTSIDERS_PER_MOLECULE` | 20 | c02 L18 | no |
| M | `UNIQ_MAX_REFS` / `UNIQ_FP_TOP` / `UNIQ_ROUNDS` | 48 / 3 / 3 | c02 L107-111 | no |
| M | `NPX_ALT_DEPTH` / `N1C_DL1_LIB_K` | 5 / 5 | c02 L124, L73 | no |
| M | `ANALOG_DUMP_K` / `ANALOG_SLOTS` / `smiles.head(5)` | 200 / (2,4,6) / 5 | c33 L11-19, 130-132 | no — same 5.5 % per molecule at any N (17/308 on the 400) |
| M | `APRIOR_N_TRAIN` / `_TREES`, `NPX_N_TRAIN`, `_NPF_N`, `_NPF_SMOOTH` | 6e4 / 300 / 2.5e4 / 3e4 / 20 | c02, c24 | no — train sizes |
| M | `_rows = _qrows[…][:32]` | 32 | c37 L362, 454, 540, 632 | **cannot** — hidden max is 9 spectra per molecule |
| S | `rows[:10]` in `_fc_evidence_order` | 10 | c37 L36 | no |
| S | top-120 peaks (N-1c, D-L1, UNIQ) | 120 | c15 L72, c16 L72, c22 L193 | no — per spectrum |
| S | `_FW_CUT` | 1.5 | c37 L21 | no |

Two dead entries worth naming so nobody spends a probe on them: `_lib_protected_mids` (c37 L285-294) is computed and **never read**, so cell 37's 0.825 library guard does nothing; and `_rows[:32]` cannot fire because `data/test.parquet` tops out at 9 spectra per molecule.

## What the budget actually covers at 400 — measured, not extrapolated

| stage | evidence | 400-list cost | vs 1500 s |
|---|---|---:|---|
| GLACIER | `work/runlogs/p531nl/gl_work/gl_out.json.meta.json`: 543 preds / 11 mols / **7.0 s** at 77.6 pred/s, GPU | **~250 s** | no bind |
| ICEBERG | no submission-env rate on disk. The only meta (`work/isobench/ice/…`, 1.8 pred/s = 39 s/mol) is contradicted by the 111.76 s smoke, so it is not the submission env; ICE is bounded only by the whole-cell time | **≤ ~2.2 ks** | **can bind** |
| fallback floor | 400 audit `n_pos_fused=11`, `n_neg_fused=1` on 12 processed lists | **~33 lists** (8.3 %, independent of N) | — |

So the honest range for lists that lose the 6-paradigm fusion at 400 is **33 to ~100**, not the 238 a whole-cell-rescaled estimate gives (that rescale divides the entire cell — checkpoint loads, four 2-seed neural forwards, formula consensus — by the ICE/GL budget, which is precisely the "rough rescaled proxy" that lied in `c13_b`). The 8.3 % floor is real; the ICE tail is a coin flip. r5's 116 lists, at ≤ 5 s/mol, sit at ~580 s and never touch the cap — the lever's r5 reach in the shipping configuration is **0 lists**, exactly the arm-b signature.

r5 clean = 116 lists: 116 with ≥ 2 candidates, 114 with ≥ 3, 81 positive-only (69.8 %), 105 with `[M+H]+` (90.5 %, versus 91.7 % in the 12-list smoke — the r5 rate reproduces the 400 rate to 1.2 pp), length p50 25. Base MRR@25 0.3266; truth at rank 1 on 31 lists, ranks 2-5 on 14, absent on 58. The only other cross-list count with an observed 400 value is the analog cut (53 eligible → 26 chosen), and it always binds.

## Idea 1 — do not fuse a list whose ICE/GL score never arrived

`kaggle/p531wcap`, **cell 37** (a base64+lzma blob; patch the decoded source and re-encode), Step 6, lines 813-815:

```python
            elif _has_g:
                _sdicts, _lams = [_gd, _v10d, _v9d, _cd, _v11d], [0.34, 0.26, 0.14, 0.14, 0.12]; _audit['n_pos_fused'] += 1
            else:
                _sdicts, _lams = [_v10d, _v9d, _cd, _v11d], [0.48, 0.22, 0.16, 0.14]; _audit['n_neg_fused'] += 1
```

→

```python
            elif _has_g:
                _sdicts, _lams = [_gd, _v10d, _v9d, _cd, _v11d], [0.34, 0.26, 0.14, 0.14, 0.12]; _audit['n_pos_fused'] += 1
            else:
                _new_preds.append(_sep.join(_cands)); _audit['n_neg_skipped'] += 1; continue
```

`_cands` there is `_fc_cands_by_mid[_mid]`, so the `assert sorted(_exp_cs) == sorted(...)` at L837 still holds, and `n_neg_fused` is not asserted anywhere (only initialised at L202 and printed).

**Price** (real code, r5 clean 116, md5 halves, 2 000 draws). I run the shipped `gl_fuse.rerank_multi` — imported from `ext/ahmedberatozer__casmi26-glacier/gl_fuse.py`, not re-implemented — exactly as L820 calls it: `_rest = list[1:]`, base `1/(i+2)`, `formulas = _fms[1:]`, channels = cell 37's own `_zscore_dict` over v10/v9/cp/v11, `lams = [0.48, 0.22, 0.16, 0.14]`, `top_n = len(_rest)`, `min_covered = 2`. Control: same fire count, same per-list displacement permutation, applied to a random other list.

| arm | lists the branch moves | fix / hurt | units | md5 halves | jitter mean | jitter p95 | P(jitter ≥ observed) |
|---|---:|---|---:|---|---:|---:|---:|
| the fallback as shipped | 107 / 116 | 1 / 12 | **−0.3164** | −0.2118 / −0.1046 | −0.0948 | +0.1692 | **0.8995** |
| **Idea 1 = skip it** (the negation) | 0 | 0 / 0 | **+0.3164** | +0.2118 / +0.1046 | +0.0948 | −0.1692 | **0.1005** |

The branch is worse than 90 % of same-shape random reorders, on both halves: **−0.00295 MRR@25 per affected list**. Skipping it is worth +0.0027 mean on the 116 lists the bench puts in that state, i.e. **+0.0002 at 400 on the 33-list floor and up to +0.0007 if ICE truncates ~100 lists**. It is a *removal*: it cannot be worse than the branch it deletes, and it costs zero seconds.

**Risk.** (a) At 400 the branch fires on the FC-ordered list, not on the r5 proxy order, so the −0.00295 magnitude may not transfer; the sign should, because the mechanism — re-sorting a same-formula group by four z-scores on top of a rank prior — is order-independent in kind. (b) One of 116 r5 lists is *helped* by the fallback, so a small loss on a small hidden subset is possible; the measured net is 12:1 against. (c) The floor case is only +0.0002, well under one private flip (±0.00182) — this is insurance, not a score.

## Idea 2 — give ICE the clock to finish 400 lists

Same cell 37, line 777:

```python
            _bgt = min(1500.0, max(120.0, (_left_now - 360.0) * 0.45)) if _is_rerun else 240.0
```

→

```python
            _bgt = min(2400.0, max(120.0, (_left_now - 360.0) * 0.72)) if _is_rerun else 240.0
```

**Price.** r5 reach is **0 fires / 0.000 units** — ~580 s of 1500 s at 116 lists, so the cap never binds on the bench and the control is degenerate (the arm-b 30→50 signature). Once Idea 1 has shipped, a truncated list and an ICE-covered list both keep their formula-consensus order, so truncation stops mattering and this arm's whole value is the 6-paradigm fusion itself, which r5 cannot see. Before Idea 1 it buys the same 33-100 lists at +0.00295 each — **0.0000 to +0.0007** — for 900 s of clock. Dominated either way.

**Risk.** +900 s of session on an 8.75 h budget, and `max(120.0, …)` hands ICE 120 s if the run is late — worse than today. Strictly dominated by Idea 1, which takes the same benefit with no clock. Ship Idea 1 only.

## Not in the top two

- **The `_an2` half cut** (c37 L324) is the only other cross-list selection outside cell 41: 53 eligible → 26 chosen at 400, so half the eligible lists are dropped on a fraction rather than on evidence. It always binds, and r5 has no analog channel, so neither side is priceable. NO-GO.
- **`_lib_protected_mids`** is dead code at 0.825; reviving it would be a new gate, not a constant.
- No arm here has a hidden-400 price. Both are reach extrapolations from a 12-molecule smoke plus one GL meta, stated wherever used; `data/test.parquet` is not the scored hidden set.

## Method and files

- Prices: `analysis/deepseek/work/t14w_price.py` — executes the shipped cell-37 prefix for `_zscore_dict`, imports the shipped `gl_fuse.rerank_multi`, and uses `n1_leakfree.load_lists(…, 'nnpop')` plus its md5 half function. Output `work/t14w_fallback.json`.
- Timing: `work/runlogs/p531nl/gl_work/gl_out.json.meta.json`; the 400-list counts are read from `work/runlogs/p531s/{e160_0524_strat_k1_6p_h1n1,apex_extlib,aprior,frozen_run_info}.json` and `work/runlogs/p531nl/analog_{audit.csv,cands.json}`.
- Subprocess semantics: `ext/ahmedberatozer__casmi26-iceberg/fuse.py` L62-83.
- Constants: `work/t14w_cells/{c02,c19,c20,c33,c37_decoded}.py` and the decoded upstream cells in `work/t14w_cells/decoded/`.
