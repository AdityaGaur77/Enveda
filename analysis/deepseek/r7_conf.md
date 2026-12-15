NO-GO for p531cf vs the shipped margin ordering — and for entropy: the instrument cannot certify any cap
reordering. On the R5 bench fire set (bench_npc, ICE-blind, guard 0.825, 4/4 rule: 45 molecules, 23 fit / 22
test) the question rests on 2 decided events, both in the md5-fit half; every test-half delta is exactly 0 and
no arm beats its jitter control. Point estimates lean pro-conf, touching zero.
Full tables: analysis/deepseek/r7_conf/r7_conf_details.md.

## Defaults rejected

1. Re-run the p531s pipeline on the bench for genuine p531s lists. Rejected: holdout molecules have no p531s
   outputs (days of GPU); the R5 composite proxy is the established instrument and reproduces the R5
   margin15 row exactly (15 fires, 0W/1L, fit −0.00049).
2. Make the v69-fair judge the primary instrument (ready-made judged list). Rejected on a measured fact: 0 of the
   119 judge molecules with 4-scorer scores are arm-a-blind (119/119 GL-covered) — the judge has no arm-a
   population. bench_npc is the only instrument; judge kept as covered-side sanity (25 fires: 0 chal-truth,
   4 leader-truth — covered swaps are pure downside).
3. Fit a conf/margin→precision model on the 45 fires and price orderings from it. Rejected: 2 events cannot
   identify it; direct measurement is what transfers. (Also rejected: top1–top2-gap conf — p531cf's
   board code softmaxes all 25 fused z; the offline arm must match.)

## Numbers (all-half dMRR, denominator 1,016; paired bootstrap 95% CI)

| arm | fires | W/L | P(chal=truth) | dMRR | paired Δ vs margin15 |
|---|---|---|---|---|---|
| margin15 shipped | 15 | 0/1 | 0.000 | −0.00049 [−0.00148,0] | — |
| conf15 p531cf | 15 | 0/0 | 0.000 | 0.00000 | +0.00049 [0,+0.00148] |
| entropy15 | 15 | 1/0 | 0.067 | +0.00082 [0,+0.00246] | +0.00131 [0,+0.00344] |

Cap 30: margin30 = margin15 (nothing decided in fires 16-30); conf30 re-admits the fit-half L (−0.00049);
entropy30 = entropy15. Overlaps: conf15∩margin15 = 11/15, entropy15∩margin15 = 1/15.

Deciles: no precision gradient in either coordinate — W at conf-decile 7 / margin-decile 8, L at conf 6 /
margin 4; Spearman vs dRR: conf +0.06, margin −0.17 (weakly negative — the shipped largest-margin rule holds the
loss and misses the win). Mechanism: leader softmax confidence is near-uniform (decile means 0.0067→0.11, max 0.21,
mostly below 1/25 — the 4/4 leader is usually not the fused-z argmax), so conf ≈ inverted margin + noise
(ρ −0.81); entropy is a third ordering (ρ(conf,H) = +0.31).

CONTROL: 120-draw random-jitter control (2% raw jitter, whole 6-arm grid refit per draw, fit-selected,
rng(7)): jitter test med = p90 = 0.00000; fit-selection takes entropy15 120/120 (it owns the fit-half W). Every
arm ties it — nothing can beat 0 on an empty test half; the control is uninformative here and failed by
all arms.

Cap 30 line: no decided event in fires 16-30 for any ordering and conf30 is strictly worse than conf15 (the L
comes back) — no offline case for p531c30.

Reading: p531cf is not offline-harmful (its 4 cap-15 fires differing from shipped are all neutral; its edge is
dodging one L) but uncertified: 2 events, empty test half, CI touching zero. Board-scale it measures
~1 event — the regime in which the shipped swap was offline-uncertifiable (R5: 0W/1L) before gaining on the
board. Treat the queued p531cf slot as a board instrument, not a measured improvement.
