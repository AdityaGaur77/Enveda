IDEA (blind lists only; NO-GO covered) — lens X disagreement, tinsel

## Defaults rejected

1. **Vote-count bonus (#scorers vs leader).** Fits any ensemble, and p531 already spends unanimity: shipped arm a (4/4, cap 15, ICE-blind) gained +0.004 on board. Count adds nothing new here.
2. **Cross-scorer variance penalty/bonus.** Generic uncertainty move, and spread signals already died on this bench (an_rowvar NO-GO, both signs).
3. **Trust the lone dissenter (V11 proxy alone beats leader).** Measured lone-agreer precision 0.00–0.14 pooled across all four proxies — no identity rescues solo dissent.

## Idea

On **ICE-blind lists only**, the swap's agreed margin ignores the named weakest neural's dissent: promote on min-margin over (V10, V9, CP) with V11 dissent ignored (3-of-4 with named dissenter), cap 15, library guard 0.825 — cell-41 arm-a variant. Why here: V11 carries the smallest e160 weight (0.08 covered / 0.14 blind); its proxy analog sb_msnlib (weakest standalone MRR, 0.146) had the highest sole-dissent precision on the fit half in both leader setups (fit 0.75 / test 0.54, fused-rank2 challenger).

## Measured (bench_npc proxies: nn_ctrl, nn_synth, sb_sverse, sb_msnlib; simulator gl_ftA)

Descriptive, challenger = argmax min-margin: vs fused leader (651 GL-covered), unanimity is worthless — na=4 precision 0.08 (10W/117L), na=4+GL 0.22. Vs blind leader z(sc)+z(pop) (1,012), na=4+GL-agree precision 0.66 (21W/11L) vs na=4+GL-dissent 0.02 (2W/86L): simulator dissent vetoes descriptively, but the continuous covered arm below does not survive jitter.

Arms: `fused+λ·z(S)`, λ on ideas3 grid fit-selected (md5 halves); jitter 200 fit-selected draws/population.

| pop (base test) | arm | λ* | fit | test [CI95] | jitter mean/p95, share≥arm |
|---|---|---|---|---|---|
| covered (0.6651) | ALL5 weakest-link | 0.2 | +0.0063 | +0.0021 [−0.0037,+0.0087] | +0.0011/+0.0078, 42% |
| covered | ID3G | 0.2 | +0.0045 | +0.0020 [−0.0040,+0.0089] | same |
| covered | NEUR4 / ID3 | 0.2 | +0.0039/+0.0042 | −0.0007 / −0.0044 | same |
| blind (0.4067) | **ID3 (ignore msnlib)** | 0.3 | +0.0313 | **+0.0109 [−0.0145,+0.0368]**, rank1 W/L 8/8 | −0.0017/+0.0092, **2.5%** |
| blind | NEUR4 (4/4) | 0.1 | +0.0076 | +0.0040 [−0.0112,+0.0209] | same, 20% |

Judge v69-fair (secondary, no verdict weight): unanimous 2/2 precision 1.00 (35W/0L), but GL train-fold memory contaminated it before.

**Verdict: IDEA.** Covered weakest-link/6-of-6 is NO-GO (jitter-equal). Blind dissenter-identity beats jitter p95, but CI crosses 0 and it is best of 6 cells (share×6 ≈ 0.15) — not board-ready. Retest at zero marginal cost once r5_swapbench has real V9/V10/V7/V11 scores on bench_npc: gate = min-margin excluding V11, blind lists only; if sole-V11-dissent precision ≥0.5 on fit there, it becomes a one-line cell-41 arm. Code: `r5x_desc1.py`, `r5x_desc2.py`, `r5x_arm2.py`, `r5x_judge.py`.
