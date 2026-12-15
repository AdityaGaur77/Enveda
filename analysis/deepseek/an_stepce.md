PENDING

**NO-GO** — no arm clears test CI > 0, the fit half rejects every drop/down-weight arm, and nothing beats the jitter control.

## Defaults rejected

1. **Re-run p524/engine-1 with stepped rows filtered** — `kaggle/` frozen; `dump_npc.pkl` prices row aggregation offline.
2. **Blanket drop / invented row weights** (peak count, ppm, intensity) — the claim is conditional (drop only when single rows exist), stepped-only molecules would lose their only rows.
3. **Retune fusion lambdas alongside** — breaks attribution; the ledger is flat in lambdas.

## Setup

bench_npc, 655 covered molecules (neural + ftA GLACIER), z(sc)+z(gl)+z(pop), md5 halves, tie-averaged MRR@25, 10k bootstrap, rank-1 W/L. Alignment exact (recomputed `feat.peaks` + monotone DP, 0 ambiguous). S0 reproduces dsv4f (0.66254 vs 0.66238) and shipped scores (max |Δ| 2e-6).

## Counts

Bench 1016: 424 stepped rows (len(ce_ev)>1); 229 molecules with ≥1; 214 with stepped+single. Covered: 156 stepped (147 also single, 9 stepped-only, 88 strict len==1); 281/2088 rows.

## Arms (neural channel; GLACIER/ICE has no per-row values — one mean per molecule)

| arm | fit | test dMRR [CI95] | W/L |
|---|---|---|---|
| S1 drop | −0.0021 | −0.0014 [−0.0052, +0.0014] | −1 |
| S2 w=0.25 | −0.0015 | −0.0009 [−0.0047, +0.0017] | −1 |
| S2 w=0.5 | −0.0013 | +0.0008 [−0.0002, +0.0022] | 0 |
| S1s strict | −0.0024 | −0.0002 [−0.0016, +0.0013] | 0 |
| w=0.5, stepped n=156 | −0.0056 | +0.0033 [−0.0006, +0.0087] | 0 |

Jitter control (300 draws, same grid, fit-selected): test p50 0.000, p95 +0.0046 all / +0.0130 stepped; the arm reaches only the 85th / 79th percentile.

## Reading

The fit half prefers keeping stepped rows in every arm; halves flip sign; rank-1 never moves. Matches nglm's caveat: the encoder trained with merged rows (26% of train), so its stepped-row scores are already calibrated — the −0.37 harm was entropy-sim space, not here.

## p524 cell (named, not made)

cell_40 `_fw_gl_items` line 70 `sp = list(ic['spectra'])` and line 72 `real_h` would take `len(s.get('ce_ev') or []) <= 1` (keep-all fallback); neural site is engine-1 frozen cell 32 `M.mean(0)`.

Scripts: `an_stepce.py`, `an_stepce_check.py` (+probe, dbg).
