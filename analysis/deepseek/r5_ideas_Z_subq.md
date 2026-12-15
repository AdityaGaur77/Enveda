GO, scoped - lens Z (model choice) - subq (soft blend: NO-GO)

## Defaults rejected

1. **Per-bucket fusion weights** (adduct x CE x mode x n_spec). Bench-tuned re-scorer arithmetic transfers at ~2 % here, and the cells are thin (109 [M+NH4]+, 174 negative).
2. **A metadata stacker picking the scorer.** `classprior.md` got +0.0006 from a light classifier; `an_gate.md` froze 34 metadata gates, none positive on the test half.
3. **k-of-4 agreement or a mode veto.** Both treat the panel as exchangeable; in one ammonium cell `nn_ctrl` nets +32 and `sb_sverse` -3.

## Idea

Judge a model by its **rank-1 overrule record**, not its MRR, then route the overrule by **ion domain**, with abstention. The p531 swap already acts only on ICE-blind lists; the open choice is which model overrules there. It fits HERE because the only rank-1 mover that ever gained on this board is that swap, where the simulator is silent.

## Measured (bench_npc, 1016 molecules, 7 neural scorers + 2 GLACIER; GL covers 655)

Net rank-1 overrule (W-L) over the blend leader:

| cell | nn_ctrl net | fit / test |
|---|---|---|
| [M+NH4]+ (109) | **+32** (44W/12L) | +13 / +19 |
| positive mode (148) | +29 | +11 / +18 |
| n_spectra = 1 (93) | +18 | +8 / +10 |
| [M-H]- (152) | -12 | -7 / -5 |
| negative mode (172) | -14 | -6 / -8 |
| GL-covered, [M+H]+ (510) | -205 | -102 / -103 |

The [M+NH4]+ cell stays **+26..+32** across six base blends (even ones already containing `nn_ctrl`); [M-H]- stays -12..-25. `sb_sverse` wins the fit-half lambda-addition (+0.034) yet nets -3 overruling in that cell (nn_ctrl +32): lambda-best is not overrule-best. Limits: the panel is a proxy (SpecBridge + project models, not V10/V9/CP/V11), so the direction transfers, not a named model; [M+NH4]+ is also high-mass (104/109 Q4), so adduct and mass are not separable here.

**Hard arm** (promote the chosen top-1 to rank 1): GL-blind test dMRR **+0.0591** (fit +0.0675), ammonium-only **+0.0848** (fit +0.0774), all-bench ammonium-only +0.0308. Random-promotion control **-0.1329** GL-blind / -0.2220 all.

**Soft arm** (base + lambda*z(S(m)), 200 jitter draws, same grid, fit-selected): mode-routed GL-blind +0.0181 (0.5 % of draws >= arm); adduct-routed all-bench +0.0139 [+0.0063, +0.0224] (0 %). But a same-shape shuffle of the chosen scores beats every arm (94-100 %): the gain is convexity, not model information.

**Judge:** 115 engine-1 vs shipped rank-1 disagreements, engine-1 right 0.635 vs 0.157.

## Recommendation

Route the swap cap by adduct: no cap on all-negative / [M-H]- lists, priority to [M+NH4]+ / positive lists; no metadata weights in the fusion. Agrees with the board's -0.007 for the negative-mode weak group.
