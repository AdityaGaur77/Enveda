NO-GO — the real cell-41 replay does not validate the V10-ratio guard: `san` gives +0.50 units but does not beat its control, `nnpop` gives −0.50, and caps 30/50 are identical on r5.

## Defaults rejected

1. Reusing C13_C's rounded `rc[0] / max(rl[0], 1e-9)` table. Rejected: the task is the exact `rc[0] >= T * rl[0]` predicate, including its zero-denominator behavior.
2. Reimplementing arm b with the neural-only `[M+H]+` proxy. Rejected: the shipping cell uses actual ICE/GL coverage, its own weights, arm-a exclusions, separate weak/non-weak caps, and cap backfilling.
3. Choosing a ratio from its full-set gain. Rejected: every nonzero ratio effect here is carried by one list. Ratio selection uses the md5 fit half only, with the test half and a 2,000-draw matched control over the same ratio grid.

## Real-cell price

`analysis/deepseek/work/t14_guard_parity.py` follows `work/c13_b_parity.py`: it execs cell index 41 directly from `kaggle/p531wcap/casmi26-p531wcap.ipynb` (cell SHA256 `79356e4a...d83fb3ffdb`). The only source changes are the requested guard and, for cap 50, `[:30]` to `[:50]` in both arm-b selection slices. Full-run fires are asserted against direct calls to the same shipping `_c2_neural` function.

Universe = 116 r5-clean hold lists; units = summed MRR@25 change, so one rank-1↔2 outcome is 0.50 units. Halves = md5 fit/test, 56/60 lists. Cached raw ICE/GL scores are supplied; the library guard is open and positive-only spectra remain the weak proxy. `fix/hurt` below means **full-cell guarded minus full-cell unguarded at the same cap**; arm a cancels. The 2,000-draw random-guard control preserves each slice's pre-cap kept count and then applies the shipping order and cap, including any backfill.

Unguarded arm-b reference at either cap:

- `san`: 24 fires, 4 fixes / 1 hurt, +1.50 units, halves +1.50 / 0.00.
- `nnpop`: 3 fires, 1 fix / 0 hurts, +0.50 units, halves 0.00 / +0.50.

| order | cap | ratio | arm-b fires kept | guard fix / hurt | Δunits | fit / test | control mean / p95 | P(control ≥ observed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| san | 30 | 1.5 | 18 | 1 / 0 | +0.50 | 0.00 / +0.50 | +0.175 / +0.50 | 0.3503 |
| san | 30 | 2.0 | 14 | 1 / 0 | +0.50 | 0.00 / +0.50 | −0.029 / +0.50 | 0.2329 |
| san | 30 | 3.0 | 13 | 1 / 0 | +0.50 | 0.00 / +0.50 | +0.009 / +0.50 | 0.2439 |
| san | 50 | 1.5 | 18 | 1 / 0 | +0.50 | 0.00 / +0.50 | +0.178 / +0.50 | 0.3558 |
| san | 50 | 2.0 | 14 | 1 / 0 | +0.50 | 0.00 / +0.50 | −0.013 / +0.50 | 0.2349 |
| san | 50 | 3.0 | 13 | 1 / 0 | +0.50 | 0.00 / +0.50 | +0.011 / +0.50 | 0.2529 |
| nnpop | 30 | 1.5 | 0 | 0 / 1 | −0.50 | 0.00 / −0.50 | −0.500 / −0.50 | 1.0000 |
| nnpop | 30 | 2.0 | 0 | 0 / 1 | −0.50 | 0.00 / −0.50 | −0.500 / −0.50 | 1.0000 |
| nnpop | 30 | 3.0 | 0 | 0 / 1 | −0.50 | 0.00 / −0.50 | −0.500 / −0.50 | 1.0000 |
| nnpop | 50 | 1.5 | 0 | 0 / 1 | −0.50 | 0.00 / −0.50 | −0.500 / −0.50 | 1.0000 |
| nnpop | 50 | 2.0 | 0 | 0 / 1 | −0.50 | 0.00 / −0.50 | −0.500 / −0.50 | 1.0000 |
| nnpop | 50 | 3.0 | 0 | 0 / 1 | −0.50 | 0.00 / −0.50 | −0.500 / −0.50 | 1.0000 |

Every `san` row merely removes the same broken leader, `AIKCUENREJQMNO` (raw ratio 1.2147); every `nnpop` row removes the same fix, `BZUDVELGTZDOIG` (raw ratio 1.1343). There is no sign flip across ratios within an order. The sign flips across list orders at every ratio, carried by one list per order: this is fit to one list, not evidence for a transferable threshold.

All actual fit-half gains are zero, so fit-only selection deterministically chooses 1.5 without inspecting test. Its test result is +0.50 on `san` and −0.50 on `nnpop`. The fit-selected null on `san` has test mean/p95 = +0.175/+0.50 at cap 30 and +0.178/+0.50 at cap 50 (p = 0.3503/0.3558). Thus no arm beats the required control. The earlier unstratified proxy p-values, 0.047–0.10, do not reproduce under the cap-stratified real-cell null.

Cap 50 has exactly the cap-30 fires because the unguarded eligible pools have only 24 (`san`) or 3 (`nnpop`) lists. It prices no hidden 31–50 additions. The six-scorer self-ranking gives zero eligible fires because its order uses the same fused score as the `fused > 0` gate; that degenerate check is not evidence either way.

## `rl[0]` sign and scale

The shipping V10 scorer is a bounded similarity, not a logit: `score_forward_v10_multi_metric` clamps its outputs to `[0,1]` (`analysis/deepseek/r5train/v10_fwdfrag_kit.py`, lines 432–443). Observed eligible leaders are all strictly positive:

| order | eligible `rl[0]` n | negative / zero / positive | min / median / max |
|---|---:|---:|---:|
| san | 24 | 0 / 0 / 24 | 0.004988 / 0.060774 / 0.599861 |
| nnpop | 3 | 0 / 0 / 3 | 0.376605 / 0.515903 / 0.647810 |

There are zero-valued V10 scores elsewhere in the top 25, but none is an eligible leader here. The old rounded/max proxy makes the same keep/drop decision as the exact predicate on every eligible row (0 mismatches at all three ratios); the failure is robustness and control, not a hidden negative-score mismatch in these runs.

The zero case is still a real guard defect. The cell already requires `rc[0] > rl[0]`. Therefore, for every requested `T >= 1`, `rl[0] = 0` implies `rc[0] > 0 = T*rl[0]`, so the guard automatically passes. A negative denominator would also automatically pass because `rc[0] > rl[0] >= T*rl[0]`; the current clipped V10 implementation does not produce one. Any future reuse would need an explicit `rl[0] > 0`, but that does not rescue this result.

## Evaluated change — do not ship

- Cell index: 41 on `kaggle/p531wcap`.
- Old text: `            if arm == 'b' and not fused > 0:`
- New text: `            if arm == 'b' and not (fused > 0 and rc[0] >= 2.0 * rl[0]):`
- Price at caps 30/50: `san` +0.50 units, fit/test 0.00/+0.50, control p = 0.2329/0.2349; `nnpop` −0.50, fit/test 0.00/−0.50, control p = 1.0. No board-score gain is claimed.
- Risk: opposite one-list effects across orders, no fit-half signal, failure to beat control, automatic passes at zero denominator, and no r5 reach for the 31–50 cap band. This does not endorse the already-queued guard notebooks or propose another probe.

Raw outputs: `analysis/deepseek/work/t14_guard_nnpop_verified.json` and `analysis/deepseek/work/t14_guard_san_six.json`; compact readout: `analysis/deepseek/work/t14_guard_summarize.py`. No notebook or HANDOFF edit, push, submission, post, or download was made.
