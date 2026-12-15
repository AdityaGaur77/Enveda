# R7_CONF details — confidence/entropy vs margin ordering of the p531s arm-a swap cap

Instruments, scripts and full tables. Main report: analysis/deepseek/r7_conf.md.
Scripts: analysis/deepseek/r7_conf/measure_conf.py (frozen protocol), supplement.py (all-half CIs, anatomy).
Caches reused verbatim from R5_SWAPBENCH: analysis/deepseek/r5bench/{pairs_npc,mols_npc}.parquet
(V10/V9/CP/V11 raw scores over the baseline top-25 of all 1,016 bench_npc molecules), keys_cache.json.
No kaggle/ or HANDOFF.md edits; nothing pushed or submitted.

## Population (measured)

- bench_npc 1,016 mols; R5 baseline composite (z(sc)+z(gl)+z(pop)) defines leader+top-25.
- Eligible-with-leader 225; ICE-blind proxy (has_gl=False) 83; + lib_max guard <0.825 → 73;
  with >=1 4/4-agreed challenger (same formula, different metric key, all 4 raws > leader) → **45 fire mols**
  (383 4/4 pairs). md5 halves: 23 fit / 22 test.
- Per-mol pick = max agreed min-margin, tie-break -fused, rank (= deployed cell + fires_from_pairs semantics).
  Among the 45 picks: **1 W** (challenger = truth, dRR +0.8333), **1 L** (leader = truth, dRR −0.5), 43 N.
  Both decided events sit in the FIT half; the test half has zero decided events.
- Guard-off sensitivity population exists (53 mols, 445 pairs) but was not run: guard-on is the deployed arm.
- v69-fair judge secondary: 0 of the 119 judge molecules with 4-scorer scores are arm-a-blind
  (has_ice/has_gl: 2/119 ICE, 119/119 GL) → the judge has NO arm-a population; kept only as a covered-side
  sanity read: 25 covered guard-on fires, 0 challenger-truth, 4 leader-truth (covered swaps are pure downside,
  consistent with the shipped blind-only design).

## conf / entropy (p531cf cell-41 code, verified by diff against analysis/outside/p531s_decoded/cell_41.py)

p531cf adds to arm a: `_fz[x] = sum(lam_k z_k(x) | z NaN->0)` over the top-25 with blind lams
(.48/.22/.16/.14 = V10/V9/CP/V11), `_conf = softmax(_fz)[leader]`, and re-sorts the cap by
`(conf asc, -margin, mid)`. Entropy arm here: `(-H, -margin, mid)`, H = -sum p ln p (nats) over the same softmax.
Margin arm: shipped `(-margin, -fused, mid)`.
Validation: this script reproduces the R5 arm-table margin15 row exactly (15 fires, 0W/1L, fit −0.00049, test 0.0).

## Arm table (dMRR denominator 1,016; test-half paired bootstrap 95% CI, 10k, rng(0); jitter 120 draws)

| arm | fires | W | L | P(chal=truth) | all dMRR | fit | test | test CI | jitter med/p90 (test) | beats jit |
|---|---|---|---|---|---|---|---|---|---|---|
| margin15 (shipped) | 15 | 0 | 1 | 0.000 | −0.00049 | −0.00049 | 0.0 | [0,0] | 0.0 / 0.0 | no (tie) |
| conf15 (p531cf) | 15 | 0 | 0 | 0.000 | 0.00000 | 0.00000 | 0.0 | [0,0] | 0.0 / 0.0 | no (tie) |
| entropy15 | 15 | 1 | 0 | 0.067 | +0.00082 | +0.00082 | 0.0 | [0,0] | 0.0 / 0.0 | no (tie) |
| margin30 | 30 | 0 | 1 | 0.000 | −0.00049 | −0.00049 | 0.0 | [0,0] | 0.0 / 0.0 | no (tie) |
| conf30 | 30 | 0 | 1 | 0.000 | −0.00049 | −0.00049 | 0.0 | [0,0] | 0.0 / 0.0 | no (tie) |
| entropy30 | 30 | 1 | 0 | 0.033 | +0.00082 | +0.00082 | 0.0 | [0,0] | 0.0 / 0.0 | no (tie) |

All-half CIs (resample all 1,016, same rng): margin15 −0.00049 [−0.00148, 0]; conf15 0 [0,0];
entropy15 +0.00082 [0, +0.00246]; cap-30 rows identical to their cap-15 rows.

## Paired all-half deltas (per-molecule pairing, 10k resamples)

- conf15 − margin15 = **+0.00049 [+0.00000, +0.00148]** — the single avoided L (r1:STRDBYSNMFUISE).
- entropy15 − margin15 = **+0.00131 [+0.00000, +0.00344]** — avoided L + added W (r1:UWARRXZVZDFPQU, dRR 0.8333).
- conf30 − margin30 = 0 [0,0] (both orderings fire the L at cap 30).
- margin30 − margin15 = 0 [0,0] (fires 16-30 add nothing decided).
- Test-half paired deltas: all exactly 0.0 (empty test half).

Cap overlap: conf15 ∩ margin15 = 11/15; entropy15 ∩ margin15 = 1/15; conf30 ∩ margin30 = 26/30.
conf15-only fires (all neutral): MYVJSVSGFJDUAQ, KNQVTQAJWRSOCN, MWAZVBLWMOGSFL, FNMWUFNPKFCWPC.
margin15-only fires: WSTILCLQPLCYEH, GSSCBNMGXJDQBM, ZWBYHLQWDBQQQU (neutral) + STRDBYSNMFUISE (the L).
conf30 extra fires vs conf15: 15, one decided (the L re-admitted).

## Deciles (45 fire mols; qcut-10; decile 1 = least confident / largest margin)

By leader confidence: W in decile 7, L in decile 6, all other deciles 0/0 — no gradient
(Spearman conf vs dRR = +0.06). By pick margin: W in decile 8 (low margin), L in decile 4 (high margin),
Spearman margin vs dRR = −0.17 (weakly NEGATIVE: the shipped largest-margin-first rule holds the loss and
misses the win on this bench). Full CSVs: deciles_conf.csv, deciles_margin.csv, fire_mols.csv.

Decided events:
- L r1:STRDBYSNMFUISE: conf 0.0204 (dec 6), margin 1.824 (dec 4), H 2.652 nats.
- W r1:UWARRXZVZDFPQU: conf 0.0295 (dec 7), margin 0.267 (dec 8), H 3.045 nats.

## Why conf is near-noise here (mechanism)

Leader softmax confidence is tiny on every fire list: decile means 0.0067 → 0.1115, max 0.207; most deciles sit
BELOW the 1/25 uniform — the 4/4-agreed leader is usually NOT the fused-z argmax. conf and margin are near-inverses
(Spearman −0.81) yet not the same axis, and conf/entropy orderings are only moderately related
(ρ(conf, H) = +0.31; entropy overlaps margin15 in 1/15 fires — a genuinely third fire set; a sharp non-leader peak
gives low H and low conf together, a flat list gives max H and uniform conf).

## Jitter control (project rule)

120 draws; 2%-of-list-sd gaussian jitter on the 4 neural raw matrices; the WHOLE arm re-runs per draw
(4/4 gate, pick, conf/entropy, orderings, caps); fit-selected within the 6-arm family; rng(7).
Fit-selection takes entropy15 in 120/120 draws (it owns the fit-half W). Jitter test dMRR median = p90 = 0.00000.
Every real arm ties the control (0.0 vs 0.0) — on a test half with zero decided events nothing can beat it;
the control is uninformative here, reported per the rule and failed by all arms including the shipped one.

## Power context

45 bench fires ≈ 18 board-scale fires (400/1,016); at the measured decided rate (2/45) the board probe measures
~1 event. The same bench returned 0W/1L for the shipped swap that later gained on the board (0.527→0.531), so this
instrument has a measured false-negative precedent for exactly this family.
